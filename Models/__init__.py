import torch
from torch.nn import NLLLoss
from torch.utils.data import DataLoader
import os
import json

from Models.RNN import RNN

MODEL_FILE = 'model.pth'
PARAM_FILE = 'params.json'

class GeneralModel():
    """
    Wrapper for several models
    """
    _model_names = {
        'RNN': RNN,
    }
    
    def __init__(
            self, model = None, model_name = None, model_path = None,
            params = None, from_pretrained = False):
        """
        Either pass in a model object, or model params
        """
        if model is None:
            if not from_pretrained:
                # Try catch exceptions
                if model_name not in self._model_names:
                    raise KeyError(f'Invalid model named {model_name}')
                if not isinstance(model_name, str):
                    raise TypeError(f'Expect model_name to be of type {str}, got {type(model_name)} instead')
                if not isinstance(model_path, str):
                    raise TypeError(f'Expect model_path to be of type {str}, got {type(model_path)} instead')
                if not isinstance(params, dict):
                    raise TypeError(f'Expect params to be of type {dict}, got {type(params)} instead')
            
                self._model = self._model_names[model_name](**params)
                self._params = params
                self._model_path = model_path
            else:
                if not isinstance(model_path, str):
                    raise TypeError(f'Expect model_path to be of type {str}, got {type(model_path)} instead')
                if not os.path.exists(model_path):
                    raise FileNotFoundError(f'Model path {model_path} not found')

                self._model = self._model = torch.load(os.path.join(model_path, MODEL_FILE))
                self._model_path = model_path
                with open(os.path.join(model_path, PARAM_FILE), 'r') as f:
                    self._params = json.load(f)

        elif isinstance(model, torch.nn.Module):
            if not from_pretrained:
                if not isinstance(model_path, str):
                    raise TypeError(f'Expect model_path to be of type {str}, got {type(model_path)} instead')

                self._model_path = model_path
        else:
            raise TypeError(f'Expect model to be of type {torch.nn.Module}, got {type(model)} instead')

    @classmethod
    def from_pretrained(cls, model_path: str):
        return cls(model_path = model_path, from_pretrained = True)

    def _load_params(self, kwargs: dict):
        self._params = {}
        for name in self.params_names:
            try:
                self._params[name] = kwargs.pop(name)
            except KeyError:
                continue

    def train(self, dataloader: DataLoader, criterion, epochs = 10, learning_rate = 0.005, device = 'cuda'):
        """
        Do the training on the whole dataset.
        """
        if not os.path.exists(self._model_path):
            os.mkdir(self._model_path)
        if device != 'cpu':
            self._model = self._model.to(torch.device(device))

        criterion = criterion()
        for i in range(epochs):
            print(f'Epoch {i} ...')
            for input_tensor, target_tensor in dataloader:
                if device != 'cpu':
                    input_tensor = input_tensor.to(torch.device(device))
                    target_tensor = target_tensor.to(torch.device(device))
                loss = self._model._train_one(input_tensor, target_tensor, criterion, learning_rate, device)
            print(f'Loss: {loss}')
            self.save()

    def save(self):
        """
        Model folder must be created at the beginning of the training phase
        """
        if os.path.exists(self._model_path):
            with open(os.path.join(self._model_path, PARAM_FILE), 'r') as f:
                json.dump(self._params, f)
            torch.save(self, os.path.join(self._model_path, MODEL_FILE))
