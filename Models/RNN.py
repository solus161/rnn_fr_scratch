import torch
from torch.nn import Module, Linear, LogSoftmax, NLLLoss
from torch.utils.data import DataLoader, Dataset, IterableDataset, Sampler
from typing import Iterable, List, Optional, Sequence, Tuple, NoReturn, Union, Any
from abc import abstractmethod

import os, sys
import subprocess
from glob import glob
from tqdm import tqdm
import json

from torch.utils.data.dataloader import _collate_fn_t, _worker_init_fn_t

from utils import line_count

class RNNDataset(IterableDataset):
    def __init__(self, folder_path: str, tokenizer, window_size = 20, *args, **kwargs) -> None:
        """
        Params:
         - folder_path: path to folder containing tokenize `.pkl` files
         - tokenizer: a tokenizer, must have `encode` method
         - window_size: maximum size for the sliding window
        """
        super().__init__(*args, **kwargs)

        self._files_list = glob(os.path.join(folder_path, '*.txt'))
        self._tokenizer = tokenizer
        self._window_size = window_size
        self._data = None
        self._current_file = None

    def _window_slicing(self, tokens: list) -> List[List[Tuple[list, int]]]:
        """
        Break a encoded line/sentence into slice with the last token as target
        """
        X = []
        Y = []
        end_index = min(self._window_size - 1, len(tokens) - 1)
        for i in range(end_index, len(tokens)):
            X.append(tokens[i + 1 - self._window_size:i])
            Y.append(tokens[i])
        
        return X, Y

    def _line_generator(self):
        for f in self._files_list:
            with open(f, 'r') as f:
                lines = f.read().split('\n')
                for line in tqdm(lines, total = len(lines)):
                    tokens = self._tokenizer.encode(line)
                    if len(tokens):
                        X, Y = self._window_slicing(tokens)
                        for x, y in zip(X, Y):
                            if not len(x):
                                continue
                            # x must be one-hot encoded
                            # Use row vector of size (1, n)
                            # Easier for later transformation
                            x_tensor = torch.zeros(size = (len(x), 1, self._tokenizer.get_vocab_size()))
                            for i, value in enumerate(x):
                                x_tensor[i, 0, value]

                                # y_tensor = torch.zeros(size = (1, self._tokenizer.get_vocab_size(), ))
                            # y_tensor[y] = 1
                            yield x_tensor, y

    def __iter__(self):
        return iter(self._line_generator())

    # def _get_file_size(self, path: str):
    #     size = subprocess.run(f'wc -l {path}', shell = True, stdout = subprocess.PIPE)
    #     size = size.stdout.decode('utf-8')
    #     size = int(size.split(' ')[0])

class RNN(Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        """
        Params:
         - input_size: size of the one-hot encoded input vector
         - hidden_size: size of the hidden state
         - output_size: size of the output vector
        """
        super().__init__()

        # Define blocks
        self.hidden_size = hidden_size
        self.W_ih = Linear(input_size + hidden_size, hidden_size)
        self.W_io = Linear(input_size + hidden_size, output_size)
        self.softmax = LogSoftmax(dim = 1)
        
    def forward(self, input, hidden) -> Tuple[torch.Tensor, torch.Tensor]:
        combined = torch.cat((input, hidden), dim = 1)
        hidden = self.W_ih(combined)
        output = self.W_io(combined)
        output = self.softmax(output)
        return output, hidden

    def initHidden(self, device = 'cuda') -> torch.Tensor:
        if device != 'cpu':
            return torch.zeros(1, self.hidden_size, device = torch.device(device))
        else:
            return torch.zeros(1, self.hidden_size)

    def _train_one(
            self, input_tensor: torch.Tensor, target_tensor: torch.Tensor,
            criterion: NLLLoss, learning_rate = 0.005, device = 'cuda') -> None:
        """
        Run training for one pair of [sentence, target]

        Params:
        - input_tensor: of size (1, n, 1, d), with 1 batch, n tokens * (1, d) size per token per batch
        - target_tensor: one-hot tensor of size (1, d), this is next word prediction task
        """
        hidden = self.initHidden()
        self.zero_grad()
        
        output = None
        for i in input_tensor[0]:
            output, hidden = self(i, hidden)
        
        # Compute loss and gradient
        if output is not None:
            loss = criterion(output, target_tensor)
            loss.backward()
            
            for p in self.parameters():
                if p.grad is not None:
                    # If rnn has only one input, the combined value has no grad
                    p.data.add_(p.grad.data, alpha = -learning_rate)
    # def _train(
    #     self, input_tensor: torch.Tensor, target_tensor: torch.Tensor,
    #     criterion: NLLLoss, learning_rate = 0.005):
    #     """
    #     Params:
    #      - input_tensor: of size (n, 1, d)
    #      - target_tensor: of size (1, d)
    #     """
    #     for i in input_tensor
