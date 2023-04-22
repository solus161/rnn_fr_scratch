import re
from typing import Iterable, List
import time
from array import array
from datetime import datetime
import os, sys
import numpy as np
from collections import namedtuple, defaultdict

PUNCS = '.,:;?!'
TOKEN_CAP = '<c>'
TOKEN_ENDWORD = '</w>'

token_count = namedtuple('token_count', 'token count')

class Tokenizer():
    """
    Base class for tokenizer
    """
    def __init__(self):
        self._vocab = set([TOKEN_CAP, TOKEN_ENDWORD])
        self._word_dict = {}    # {word: [tokens, count]}
        pass
    
    @staticmethod
    def _preprocess_text(text: str):
        """
        Do the followings:
         - Strip off extra spaces
         - Split words, numbers, and punctuations. Punctuations are treated as separated tokens, see https://graphics.cs.wisc.edu/WP/vep/tokenization/
        
        Params:
         - text: a full sentence for best result, else using NLTK 
        
        This is for English. Different languages may treat non-word tokens differently.
        """
        output = []
        pattern_space_many = '\s+'
        pattern_puncs = '(\.|,|:|;|\?|!|\s|—|‘|’)+'

        # Numbers must stand on their own, taking a whole word
        # if numbers come with st else, they will not be considered number
        patterns_number = [
            '(^\d+(\.\d+)*$)', '(^\d+(\,\d+)*$)',
            '(^\d{1,3}(\,\d{3})*(\.\d+)*$)', '(^\d{1,3}(\.\d{3})*(\,\d+)*$)'
        ]
        pattern_number = '|'.join(patterns_number)

        # Strip off extra spaces
        text = re.sub(pattern_space_many, ' ', text)

        # First, split using space
        parts = re.split('\s', text)
        for part in parts:
            # Check if the part matches a whole number
            matched = re.match(pattern_number, part)
            if matched is not None:
                output.append(part)
                continue

            # Split based on punctuation
            splited_part = re.split(pattern_puncs, part)
            output.extend(splited_part)

        return output

    def _build_word_dict(self, texts: List[str], token_endword = TOKEN_ENDWORD, token_cap = None):
        pass
    
    def _build_vocab(self, text: str, vocab_size: int):
        """
        Build vocab from a text body
        """
        pass
    
    def tokenize(self, text: str):
        """
        Return a text as list of tokens
        """
        words_tokens = self._basic_tokenize(text)
        words = [''.join(i) for i in words_tokens]

        print(words)
        
        output = []
        for word in words:
            i = 0
            j = len(word)
            tokens = []
            while True:
                if i >= j:
                    break

                if word[i:j] in self._vocab:
                    tokens.append(word[i:j])
                    i = j
                    j = len(word) - (j - i)
                    print(word[i:j])
                    continue
                
                j -= 1
            print(output)
            output.append(tokens)
        return output

    def build_vocab(self, text_path: List[str], vocab_size: int, vocab_path: str):
        pass

    def from_vocab_file(self, vocab_path: str):
        """
        Import vocab from txt file
        """
        with open(vocab_path, 'r') as f:
            self._vocab = f.read().split('\n')

    def _to_vocab_file(self, vocab_path: str):
        default_path = f'vocab_{datetime.strftime(datetime.now(), "%Y%m%d_%H%M%S")}.txt'
        if not os.path.exists(vocab_path):
            print(f'Path to vocab file {vocab_path} does not exist, saving to {default_path}.')
            path = default_path
        else:
            path = vocab_path

        with open(path, 'w') as f:
            f.write('\n'.join(self._vocab))

class BytePair(Tokenizer):
    def _merge_tokens(self, token_pair: str):
        # Replace the old pair by new token
        for word, (tokens, count) in self._word_dict.items():
            if token_pair not in word:
                continue
            
            for i in range(len(tokens) - 1):
                try:
                    if tokens[i] + tokens[i + 1] == token_pair:
                        tokens[i] = token_pair
                        tokens.pop(i + 1)
                        self._word_dict[word] = [tokens, count]
                except IndexError:
                    break
        return word
    
    def _build_word_dict(self, texts: List[str], token_endword = TOKEN_ENDWORD, token_cap = None):
        """
        Prepare for the vocab building process.

        Params:
         - text: list of sentences
         - token_enword: a special token added at the end of each whole-word token
         - token_cap: a special token added before lowered capitalized letters, this will help reduce vocab size
        
        Return: dict of word: [list of token, word count]
        """
        texts_words = []
        for text in texts:
            if token_cap is not None:
                for c in text:
                    self._vocab.add(c.lower())
            else:
                for c in text:
                    self._vocab.add(c)

            tokens_words = self._preprocess_text(text)
            
            for word in tokens_words:
                tokens = []
                if token_cap is not None:
                    tokens = []
                    for w in word:
                        if w.isupper():
                            tokens.append(token_cap)
                            tokens.append(w.lower())
                    word = ''.join(tokens)
                else:
                    tokens += word
                tokens += token_endword
                if word not in self._word_dict:
                    self._word_dict[word] = [tokens, 1]
                else:
                    count = self._word_dict[word][1]
                    self._word_dict[word][1] = count + 1

    def _build_vocab(self, vocab_size: int):
        # To store all token pairs together with count
        # Token pair count will not change unless unvolved tokens are merged
        # or when a token is added into vocab
        token_pairs = {}
        
        for word, (tokens, count) in self._word_dict.items():
            for i in range(len(tokens) - 1):
                token_pair = ''.join(tokens[i:i + 2])
                if token_pair not in token_pairs:
                    token_pairs[token_pair] = count
                else:
                    token_pairs[token_pair] += count
        
        # Convert the count dict to list, so dont have to sort later
        token_pairs = [token_count(k, v) for k, v in sorted(token_pairs.items(), key = lambda x: x[1], reverse = True)]

        # Add to vocab, reset count to -1
        # self._vocab.add(top_pair)
        # token_pairs[top_pair] = -1
        self._vocab.add(token_pairs[0].token)
        
        # Replace the old pair by new token
        self._merge_tokens(token_pairs[0].token)
        latest_pair = token_pairs[0].token
        token_pairs.pop(0)

        print(f'Initial vocab length: {len(self._vocab)}')

        # Vocab building loop
        # Update only tokens created from latest one
        merged = True
        iter_count = 0
        time_start = time.time()
        while True:
            # print(words)
            # for i in token_pairs[:20]:
            #     print(i)
            
            # input()

            size = len(self._vocab)
            if size >= vocab_size or merged == False:
                break
            
            # Loop through word in dict, then pair of token in word
            # if the pair contains the latest most common pair, account for new pair
            new_tokens = {}
            for word, (tokens, count) in self._word_dict.items():
                for i in range(len(tokens) - 1):
                    pair = tokens[i:i + 2]
                    if latest_pair in pair:
                        pair = ''.join(pair)
                        if pair not in new_tokens:
                            new_tokens[pair] = count
                        else:
                            new_tokens[pair] += count
            new_tokens = [token_count(k, v) for k, v in sorted(new_tokens.items(), key = lambda x: x[1], reverse = True)]
            
            if new_tokens:
                token_pairs.extend(new_tokens)

            # # Sort token pair count, is there a better way to sort?
            # for i in token_pairs:
            #     print(i)
            token_pairs = sorted(token_pairs, key = lambda item: item[1], reverse = True)
            # token_pairs = sort_insertion(token_pairs, key = lambda item: item.count, reverse = True)
            # top_pair = list(token_pairs.keys())[0]
            
            top_pair = token_pairs[0].token

            # Add top_pair to vocab, reset count to -1
            if top_pair in self._vocab:
                return True
            self._vocab.add(top_pair)
            # token_pairs[top_pair] = -1

            # Replace the old pair by new token
            self._merge_tokens(top_pair)
            token_pairs.pop(0)

            # print(words)
            latest_pair = top_pair
            iter_count += 1
            # print(iter_count)
            # print(len(self._vocab))
        
        # Sort vocab by string len, this will fasten lookup
        self._vocab = list(self._vocab)
        self._vocab = sorted(self._vocab, key = lambda item: len(item), reverse = True)
        print(f'Nbr of iteration {iter_count}, {round((time.time() - time_start)/iter_count, 5)}s per iter')
    
    def build_vocab(self, text_path: List[str], vocab_size: int, vocab_path: str):
        """
        Build vocab from a number of text files. Make sure that each sentence has its own line.
        End result is exported into .txt file.
        """
        # Build the word dict first
        print('Building word list')
        for p in text_path:
            with open(p, 'r') as f:
                data = f.read().split('\n')
            self._update_word_dict(data, TOKEN_ENDWORD, None)
        
        self._build_vocab(vocab_size = vocab_size)
        self._to_vocab_file(vocab_path = vocab_path)

    def encode(self, text: str) -> List[list]:
        # Convert text to individual token first
        words = self._initial_encode(text)

        stop = True
        while True:
            if stop:
                break

            for i, tokens in enumerate(words):
                for i in range(len(tokens)):
                    token_pair = ''.join(tokens[i:i + 2])
                    if token_pair in self._vocab:
                        tokens = tokens[:i] + [token_pair] + tokens[i+2:]
                        words[i] = tokens
                        stop = False
            
        return words

class Unigram(Tokenizer):
    def __init__(self):
        super().__init__()
        self._tokens = {}   # {token: prob}

    def _build_word_dict(self, texts: List[str], token_endword = TOKEN_ENDWORD, token_cap = None):
        pass
    
    def _build_graph(cls, word: str):
        """
        Find shorted graph to split a word into tokens
        """
        pass