import torch
from torch.utils.data import DataLoader
from torch.nn import NLLLoss

from Models import GeneralModel
from Models.RNN import RNNDataset, RNN
from Tokenizer import BytePair

DATA_FOLDER = 'data'
MODEL_FOLDER = 'models/rnn_sherlockhomes'
DEVICE = 'cuda'

if __name__ == '__main__':
    tokenizer = BytePair(vocab_file = 'vocab.txt')
    dataset = RNNDataset(folder_path = DATA_FOLDER, tokenizer = tokenizer, window_size = 10)
    dataloader = DataLoader(dataset, batch_size = 1, shuffle = False)

    params = {
        'input_size': tokenizer.get_vocab_size(),
        'hidden_size': 64,
        'output_size': tokenizer.get_vocab_size()
    }

    model = GeneralModel(
        model_name = 'RNN', model_path = MODEL_FOLDER, params = params)
    
    model.train(dataloader, criterion = NLLLoss, epochs = 1, device = 'cuda')
