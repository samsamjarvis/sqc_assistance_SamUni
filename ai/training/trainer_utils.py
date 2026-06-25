import torch.optim as optim
from torch.optim.lr_scheduler import StepLR

def get_optimizer(model,lr=1e-3,weight_decay=0.01):
    return optim.AdamW(model.parameters(),lr =lr,weight_decay=weight_decay)

def get_scheduler(optimizer,step_size=30,gamma=0.5):
    return StepLR(optimizer, step_size=step_size, gamma=gamma)

def save_checkpoint(model,optimizer,epoch,path):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch
    },path)
    