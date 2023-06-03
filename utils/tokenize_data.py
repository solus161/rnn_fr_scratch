from Tokenizer import BytePair
from glob import glob
import os

OUTPUT_FOLDER = 'data_tokenized'

if __name__ == '__main__':
    files = glob('data/story_*.txt')
    tokenizer = BytePair('vocab.txt')

    output = []
    for f in files:
        print(f'Encoding {f}')
        file_name = f.split('/')[-1][:-4]
        tokenizer.encode_file(f, os.path.join(OUTPUT_FOLDER, file_name + '.pkl'))