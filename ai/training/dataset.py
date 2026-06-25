import torch
from torch.utils.data import Dataset
import json



class QADataset(Dataset):
    def __init__(self,qa_pairs,tokenizer,max_len=50):
        self.qa_pairs = qa_pairs #list of (question,answer)
        self.tokenizer = tokenizer
        self.max_len = max_len
        
        def __len__(self):
            return len(self.qa_pairs)
        
        def __getitem__(self,idx):
            q,a = self.qa_pairs[idx]
            q_tokens = [self.tokenizer.get(t,1)for t in q.split()] #1 = UNK ---> variants of a symbol in natural language processing and machine translation to indicate an out-of-vocabulary word
            a_tokens = [self.tokenizer.get(t,1) for t in a.split()]
            
            #add BOS/EOS  ---> BOS:beginning of sequence , EOS:end of sequence(دنباله)
            
            q_tokens = [2] + q_tokens +[3]
            a_tokens = [2] + a_tokens +[3]
            
            #padding ---> a critical technique used to manage the spatial dimensions of input data
            
            q_tokens = q_tokens[:self.max_len] + [0]*(self.max_len - len(q_tokens))
            
            a_tokens = a_tokens[:self.max_len] + [0]*(self.max_len - len(a_tokens))
            
            return torch.tensor(q_tokens),torch.tensor(a_tokens)