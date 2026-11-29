"""Shared model / data code for the brain-MRI XAI pipeline (adapted from deepfindr/xai-series 05_lrp.py)."""
import copy, hashlib, os, random
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms

SEED = 42
TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
IMG_SIZE = 255  # as in the starter script
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SPLIT = 24  # vgg16.features[:24] = conv1..conv4 + pool4 (frozen); features[24:] = conv5 block (trained)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


TF = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(),
                         transforms.Normalize(MEAN, STD)])
TF_RAW = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()])


def datasets():
    tr = torchvision.datasets.ImageFolder(root=TRAIN_ROOT, transform=TF)
    te = torchvision.datasets.ImageFolder(root=TEST_ROOT, transform=TF)  # starter bug fixed: was TRAIN_ROOT
    assert tr.class_to_idx == te.class_to_idx
    return tr, te


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


class CNNModel(nn.Module):
    """Same wrapper as the starter (attribute name `vgg16` kept so the LRP code applies)."""
    def __init__(self, pretrained=True):
        super().__init__()
        w = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None  # `pretrained=True` is deprecated
        self.vgg16 = models.vgg16(weights=w)
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, 4)
        for m in self.modules():  # non-inplace ReLU so forward hooks (Grad-CAM) see clean activations
            if isinstance(m, nn.ReLU):
                m.inplace = False

    def forward(self, x):
        return self.vgg16(x)

    def head(self, pool4):
        """Forward from cached pool4 features (identical maths to forward for the trained part)."""
        v = self.vgg16
        x = v.features[SPLIT:](pool4)
        x = torch.flatten(v.avgpool(x), 1)
        return v.classifier(x)


# ---------------------------------------------------------------- LRP (starter code, adapted)
def new_layer(layer, g):
    layer = copy.deepcopy(layer)
    try: layer.weight = torch.nn.Parameter(g(layer.weight))
    except AttributeError: pass
    try: layer.bias = torch.nn.Parameter(g(layer.bias))
    except AttributeError: pass
    return layer


def dense_to_conv(layers):
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            if i == 0:
                m, n = 512, layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 7)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 1)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            newlayer.bias = nn.Parameter(layer.bias)
            newlayers += [newlayer]
        else:
            newlayers += [layer]
    return newlayers


LB = (torch.zeros(1, 3, 1, 1) - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)
HB = (torch.ones(1, 3, 1, 1) - torch.tensor(MEAN).view(1, 3, 1, 1)) / torch.tensor(STD).view(1, 3, 1, 1)


def apply_lrp_on_vgg16(model, image, target=None):
    """Composite LRP for VGG16 following the starter / Montavon et al. (2019).
    Changes vs starter: explicit target class, model in eval mode (dropout off), z^B rule at the
    input layer (pixels are bounded after normalisation), returns (relevance, logits).
    Layer groups (index in the flattened list): 0 = input conv (z^B); 1-16 = LRP-gamma (0.25);
    17-30 = LRP-epsilon (0.25*std); >=31 (avgpool + dense-as-conv) = LRP-0."""
    model.eval()
    image = torch.unsqueeze(image, 0).to(device)
    layers = list(model.vgg16._modules['features']) + [model.vgg16._modules['avgpool']] \
        + dense_to_conv(list(model.vgg16._modules['classifier']))
    n_layers = len(layers)
    activations = [image] + [None] * n_layers
    with torch.no_grad():
        for layer in range(n_layers):
            if layer == 32:
                activations[layer] = activations[layer].reshape((1, 512, 7, 7))
            activation = layers[layer].forward(activations[layer])
            if isinstance(layers[layer], torch.nn.modules.pooling.AdaptiveAvgPool2d):
                activation = torch.flatten(activation, start_dim=1)
            activations[layer + 1] = activation
    logits = activations[-1].reshape(1, -1).detach().clone()
    if target is None:
        target = int(logits.argmax())
    mask = torch.zeros_like(activations[-1]); mask.view(-1)[target] = 1.0
    relevances = [None] * n_layers + [activations[-1] * mask]  # R_out = logit of target class only
    for layer in range(0, n_layers)[::-1]:
        current = layers[layer]
        if isinstance(current, torch.nn.MaxPool2d):
            layers[layer] = torch.nn.AvgPool2d(2)
            current = layers[layer]
        if isinstance(current, (torch.nn.Conv2d, torch.nn.AvgPool2d, torch.nn.Linear)):
            A = activations[layer].data.requires_grad_(True)
            if layer == 0:  # z^B rule for the pixel layer
                lb = (A.data * 0 + LB.to(device)).requires_grad_(True)
                hb = (A.data * 0 + HB.to(device)).requires_grad_(True)
                z = current.forward(A) - new_layer(current, lambda p: p.clamp(min=0)).forward(lb) \
                    - new_layer(current, lambda p: p.clamp(max=0)).forward(hb)
                z = z + 1e-6  # z >= 0 under z^B; stabiliser added after subtraction (float32-safe)
                s = (relevances[1] / z).data
                (z * s).sum().backward()
                relevances[0] = (A * A.grad + lb * lb.grad + hb * hb.grad).data
                continue
            # stabiliser is sign-aware (z + eps*sign(z), sign(0)=+1): the starter added +eps, which can
            # drive a negative z exactly to 0 and produce NaN relevance
            sgn = lambda z: (z >= 0).float() * 2 - 1
            if layer <= 16:
                rho = lambda p: p + 0.25 * p.clamp(min=0); incr = lambda z: z + 1e-9 * sgn(z)
            if 17 <= layer <= 30:
                rho = lambda p: p; incr = lambda z: z + (1e-9 + 0.25 * ((z ** 2).mean() ** .5).data) * sgn(z)
            if layer >= 31:
                rho = lambda p: p; incr = lambda z: z + 1e-9 * sgn(z)
            z = incr(new_layer(current, rho).forward(A))
            s = (relevances[layer + 1] / z).data
            (z * s).sum().backward()
            relevances[layer] = (A * A.grad).data
        else:
            relevances[layer] = relevances[layer + 1]
    return relevances[0], logits, target


# ---------------------------------------------------------------- Grad-CAM
def grad_cam(model, image, target=None, layer_idx=29):
    """Grad-CAM (Selvaraju et al., 2017) on vgg16.features[29] (ReLU after conv5_3, 15x15 for 255 input)."""
    model.eval()
    store = {}
    h = model.vgg16.features[layer_idx].register_forward_hook(lambda m, i, o: store.__setitem__("A", o))
    x = image.unsqueeze(0).to(device).requires_grad_(False)
    logits = model(x)
    h.remove()
    if target is None:
        target = int(logits.argmax())
    A = store["A"]
    g = torch.autograd.grad(logits[0, target], A)[0]
    w = g.mean(dim=(2, 3), keepdim=True)  # global-average-pooled gradients = channel weights
    cam_raw = (w * A).sum(1, keepdim=True)
    cam = torch.relu(cam_raw)
    cam_up = torch.nn.functional.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
    return cam_up[0, 0].detach().cpu().numpy(), cam_raw[0, 0].detach().cpu().numpy(), logits.detach(), target
