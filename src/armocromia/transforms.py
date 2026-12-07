from torchvision import transforms as T

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalization(backbone: str) -> T.Normalize:
    if backbone.startswith("farl"):
        return T.Normalize(CLIP_MEAN, CLIP_STD)
    return T.Normalize(IMAGENET_MEAN, IMAGENET_STD)


def train_transform(cfg: dict) -> T.Compose:
    a = cfg["augment"]
    cj = a["color_jitter"]
    return T.Compose([
        T.Resize((a["resize"], a["resize"])),
        T.RandomCrop(a["crop"]),
        T.RandomHorizontalFlip(a["hflip_p"]),
        T.ColorJitter(brightness=cj["brightness"], contrast=cj["contrast"], saturation=cj["saturation"]),
        T.RandomAdjustSharpness(a["sharpness"]["factor"], p=a["sharpness"]["p"]),
        T.ToTensor(),
        normalization(cfg["backbone"]),
    ])


def eval_transform(cfg: dict) -> T.Compose:
    a = cfg["augment"]
    return T.Compose([
        T.Resize((a["resize"], a["resize"])),
        T.CenterCrop(a["crop"]),
        T.ToTensor(),
        normalization(cfg["backbone"]),
    ])
