import torch
import numpy as np
from torchvision import datasets, transforms
from torchvision.models import inception_v3
from torch.utils.data import DataLoader, Dataset
import scipy.linalg
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CustomImageDataset(Dataset):
    def __init__(self, images, transform=None):
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image, label = self.images[idx]


        if self.transform:
            image = self.transform(image)
        return image, label

def get_transform():
    return transforms.Compose([
        transforms.Resize((299, 299)),
        transforms.Lambda(lambda x: x if isinstance(x, torch.Tensor) else transforms.ToTensor()(x)),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

def load_data(batch_size=32, real_set=None, generated_set=None):
    transform = get_transform()

    if isinstance(real_set, list):
        real_images = CustomImageDataset(real_set, transform=transform)
    else:
        real_images = real_set

    if isinstance(generated_set, list):
        generated_images = CustomImageDataset(generated_set, transform=transform)
    else:
        generated_images = generated_set

    real_loader = DataLoader(real_images, batch_size=batch_size, shuffle=False)
    generated_loader = DataLoader(generated_images, batch_size=batch_size, shuffle=False)
    for images, _ in real_loader:
        break
    return real_loader, generated_loader

def load_model():
    model = inception_v3(pretrained=True, transform_input=False)
    model = model.to(device)
    model.eval()
    return model


def get_features(model, images):
    images = images.to(device)
    with torch.no_grad():
        features = model(images)
    return features


def get_batch_features(model, loader):
    all_features = []
    for batch in loader:
        images= batch['image']
        features = get_features(model, images)
        all_features.append(features)
    return torch.cat(all_features)


def calculate_mu_sigma(features):
    mu = features.mean(dim=0).cpu().numpy()
    sigma = np.cov(features.cpu().numpy(), rowvar=False)
    return mu, sigma


def calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen):

    diff = mu_real - mu_gen
    fid = np.sum(diff ** 2)


    cov_sqrt, _ = scipy.linalg.sqrtm(sigma_real @ sigma_gen, disp=False)
    if np.iscomplexobj(cov_sqrt):
        cov_sqrt = cov_sqrt.real
    fid += np.trace(sigma_real + sigma_gen - 2 * cov_sqrt)

    return fid


def get_fid(batch_size=32, real_set=None, generated_set=None):
    real_loader, generated_loader = load_data(batch_size, real_set, generated_set)
    model = load_model()
    features_real = get_batch_features(model, real_loader)
    features_generated = get_batch_features(model, generated_loader)
    mu_real, sigma_real = calculate_mu_sigma(features_real)
    mu_gen, sigma_gen = calculate_mu_sigma(features_generated)
    fid_value = calculate_fid(mu_real, sigma_real, mu_gen, sigma_gen)
    return fid_value


