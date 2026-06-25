import torch

def collate_fn(batch):
    questions,answers = zip(*batch)
    return torch.stack(questions),torch.stack(answers)

