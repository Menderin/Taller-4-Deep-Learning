import torch
from src.models.convolutional_autoencoder import ConvolutionalAutoencoder
from src.models.variational_autoencoder import VariationalAutoencoder
from src.models.gan import DCGANGenerator, DCGANDiscriminator

x = torch.randn(2, 3, 128, 128)

cae = ConvolutionalAutoencoder(in_channels=3, latent_dim=128)
print("CAE:", cae(x).shape)  # esperado: [2, 3, 128, 128]

vae = VariationalAutoencoder(in_channels=3, latent_dim=128)
mu, logvar = vae.encode(x)
z = vae.reparameterize(mu, logvar)
print("VAE:", vae.decode(z).shape)  # esperado: [2, 3, 128, 128]

gen = DCGANGenerator(latent_dim=100, out_channels=3)
noise = torch.randn(2, 100, 1, 1)
fake = gen(noise)
print("GAN gen:", fake.shape)  # esperado: [2, 3, 128, 128]

disc = DCGANDiscriminator(in_channels=3)
print("GAN disc:", disc(fake).shape)  # esperado: [2]
