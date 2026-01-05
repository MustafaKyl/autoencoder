#%% import libraries
import torch
import torch.nn as nn
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import torch.optim as optim
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# %% Load Dataset

BATCH_SIZE = 64

transform = transforms.Compose([transforms.ToTensor()
                               ])

train_dataset = datasets.FashionMNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = datasets.FashionMNIST(root='./data', train=False, transform=transform, download=True)


train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)



images, labels = next(iter(train_loader))

torch.unique(images)

# %% Generate Model

class AutoEncoder(nn.Module):
    def __init__(self):
        super(AutoEncoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Flatten(), 
            nn.Linear(28*28, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )


        # Decoder

        self.decoder = nn.Sequential(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 28*28),
            nn.Sigmoid(),
            nn.Unflatten(1, (1, 28, 28)), 
          
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded





# %% Train Model

# Early Stopping

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience 
        self.min_delta = min_delta 
        self.best_loss = None
        self.counter = 0 

    def __call__(self, loss):
        
        if self.best_loss is None or loss < (self.best_loss - self.min_delta):
            self.best_loss = loss
            self.counter = 0

        else:
            self.counter += 1

        if self.counter >= self.patience:
            return True 

        return False 



model = AutoEncoder().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.MSELoss(reduction='mean')
num_epochs = 50
early_stopping = EarlyStopping()

def train_model(model, optimizer, criterion, early_stopping, num_epochs):

    model.train()
    for epoch in range(num_epochs):
        total_loss = 0
        total_size = 0
        for image, _ in train_loader:
            image = image.to(device)
            optimizer.zero_grad()
            output = model(image)
            loss = criterion(output, image)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * image.size(0)
            total_size += image.size(0)

        avg_loss = total_loss / total_size    
        print(f'{epoch + 1}. epoch Loss degeri: {avg_loss:.4f}')

    
        if early_stopping(avg_loss):
            print(f'early stopping at epoch {epoch + 1}')
            break


train_model(model, optimizer, criterion, early_stopping, num_epochs)


# %% Test and Evaluate Model
import torchvision.utils as vutils
model.eval()

with torch.no_grad():
    images, _ = next(iter(test_loader))
    output = model(images.to(device)).cpu()
    plt.figure(figsize=(10, 10))
    images.device
    output.device
    grid_real = vutils.make_grid(images[:8], nrow=4, normalize=True)
    grid_generated = vutils.make_grid(output[:8], nrow=4, normalize=True)
    plt.title('Real images')
    plt.axis('off')
    plt.imshow(np.transpose(grid_real.numpy(), (1, 2, 0)))
    plt.show()
    plt.title('Generated images')
    plt.axis('off')
    plt.imshow(np.transpose(grid_generated.numpy(), (1, 2, 0)))
    plt.show()








