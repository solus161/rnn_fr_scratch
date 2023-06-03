import re
from typing import Iterable, List
import time
from array import array
from datetime import datetime
import os, sys
import numpy as np
from collections import namedtuple, defaultdict
from nltk import word_tokenize, sent_tokenize
import pickle as pkl
from typing import List, Tuple
from abc import abstractmethod

PUNCS = '.,:;?!'
TOKEN_CAP = '<c>'
TOKEN_ENDWORD = '</w>'

token_count = namedtuple('token_count', 'token count')

class Tokenizer():
    """
    Base class for tokenizer
    """
    def __init__(self, vocab_file = None):
        if vocab_file is None:
            self._vocab = set([TOKEN_CAP, TOKEN_ENDWORD])
            self._word_dict = {}    # {word: [tokens, count]}
        else:
            with open(vocab_file, 'r') as f:
                self._vocab = f.read().split('\n')
    
    def _preprocess_text(self, text: str) -> List[str]:
        """
        Do the followings:
         - Strip off extra spaces
         - Split words, numbers, and punctuations. Punctuations are treated as separated tokens, see https://graphics.cs.wisc.edu/WP/vep/tokenization/
        
        Params:
         - text: a full sentence for best result.
        
        This is for English. Different languages may treat non-word tokens differently.
        """
        output = []
        pattern_space_many = '\s+'
        # pattern_puncs = '(\.|,|:|;|\?|!|\s|—|‘|’)+'

        # Numbers must stand on their own, taking a whole word
        # if numbers come with st else, they will not be considered number
        patterns_number = [
            '(^\d+(\.\d+)*$)', '(^\d+(\,\d+)*$)',
            '(^\d{1,3}(\,\d{3})*(\.\d+)*$)', '(^\d{1,3}(\.\d{3})*(\,\d+)*$)'
        ]
        pattern_number = '|'.join(patterns_number)

        # Strip off extra spaces
        text = re.sub(pattern_space_many, ' ', text)

        # First, word tokenizing
        parts = word_tokenize(text, language = 'english')
        # parts = re.split('\s', text)
        for part in parts:
            if not len(part):
                continue

            # Check if the part matches a whole number
            matched = re.match(pattern_number, part)
            if matched is not None:
                output.append(part)
                continue

            # Split based on punctuation
            # splited_part = re.split(pattern_puncs, part)
            output.append(part)

        return output

    @abstractmethod
    def _build_word_dict(self, texts: List[str], token_endword = TOKEN_ENDWORD, token_cap = None):
        pass
    
    @abstractmethod
    def _build_vocab(self, text: str, vocab_size: int):
        """
        Build vocab from a text body
        """
        pass

    def _tokenize(self, words: List[str]):
        """
        Return a text as list of tokens
        """     
        output_tokens = []
        output_ids = []
        for word in words:
            i = 0
            j = len(word)
            tokens = []
            ids = []
            while True:
                if i >= j:
                    break

                if word[i:j] in self._vocab:
                    tokens.append(word[i:j])
                    ids.append(self._vocab.index(word[i:j]))
                    i = j
                    j = len(word) - (j - i)
                    continue
                
                j -= 1
            output_tokens.extend(tokens)
            output_ids.extend(ids)
        return output_tokens, output_ids

    @abstractmethod
    def build_vocab(self, text_path: List[str], vocab_size: int, vocab_path: str):
        pass

    def _to_vocab_file(self, vocab_path: str):
        default_path = f'vocab_{datetime.strftime(datetime.now(), "%Y%m%d_%H%M%S")}.txt'
        # if not os.path.exists(vocab_path):
        #     print(f'Path to vocab file {vocab_path} does not exist, saving to {default_path}.')
        #     path = default_path
        # else:
        #     path = vocab_path
        path = vocab_path
        with open(path, 'w') as f:
            f.write('\n'.join(self._vocab))

    @abstractmethod
    def encode(self, text: str) -> Tuple[List[str], List[int]]:
        """
        Convert text, prefereably a sentence, to individual tokens

        Return: tuple of list of token and list of id
        """
        pass

    @abstractmethod
    def decode(self, ids: list) -> List[str]:
        output = []
        for i in ids:
            output.append(self._vocab[i])
        return output

    def get_vocab_size(self):
        return len(self._vocab)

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
    
    def _preprocess_text(self, text: str, token_endword = TOKEN_ENDWORD, token_cap = TOKEN_CAP) -> List[str]:
        """
        Return a list of string including char and special tokens
        """
        words = super()._preprocess_text(text)
        output = []
        for word in words:
            tokens = []
            if token_cap is not None:
                for w in word:
                    if w.isupper():
                        tokens.append(token_cap)
                        tokens.append(w.lower())
                    else:
                        tokens.append(w)
            else:
                tokens.append(word.split())
            tokens.append(token_endword)
            output.append(tokens)
            # output.append(''.join(tokens))
        # if output[0] == '':
        #     return output[1:]
        return output
    
    def _build_word_dict(self, texts: List[str], token_endword = TOKEN_ENDWORD, token_cap = None):
        """
        Prepare for the vocab building process.

        Params:
         - text: list of sentences
         - token_enword: a special token added at the end of each whole-word token
         - token_cap: a spython3pecial token added before lowered capitalized letters, this will help reduce vocab size
        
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
            
            for tokens in tokens_words:
                # tokens = []
                # if token_cap is not None:
                #     tokens = []
                #     for w in word:
                #         if w.isupper():
                #             tokens.append(token_cap)
                #             tokens.append(w.lower())
                #         else:
                #             tokens.append(w)
                #     # word = ''.join(tokens)
                # else:
                #     tokens.extend(word)
                # tokens.append(token_endword)
                word = ''.join(tokens)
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
        max_count = 0
        top_pair = None
        
        for word, (tokens, count) in self._word_dict.items():
            for i in range(len(tokens) - 1):
                token_pair = ''.join(tokens[i:i + 2])
                if token_pair not in token_pairs:
                    token_pairs[token_pair] = count
                else:
                    token_pairs[token_pair] += count
                
                if token_pairs[token_pair] > max_count:
                    top_pair = token_pair
                    max_count = token_pairs[token_pair]
        
        # sorted is quite fast already, no way to further improving it
        token_pairs = {k: v for k, v in sorted(token_pairs.items(), key = lambda x: x[1], reverse = True)}

        # Add to vocab, reset count to -1
        # self._vocab.add(top_pair)
        # token_pairs[top_pair] = -1
        self._vocab.add(top_pair)
        
        # Replace the old pair by new token
        self._merge_tokens(top_pair)
        latest_pair = top_pair
        token_pairs.pop(top_pair)

        print(f'Initial vocab length: {len(self._vocab)}')

        # Vocab building loop
        # Update only tokens created from latest one
        merged = True
        iter_count = 0
        time_start = time.time()
        while True:
            size = len(self._vocab)
            if size >= vocab_size:
                print(size)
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
            
            token_pairs.update(new_tokens)
            token_pairs = {k: v for k, v in sorted(token_pairs.items(), key = lambda item: item[1], reverse = True)}
            top_pair = list(token_pairs.keys())[0]

            # Add top_pair to vocab, pop out of the pair dict
            self._vocab.add(top_pair)

            # Replace the old pair by new token
            self._merge_tokens(top_pair)
            latest_pair = top_pair
            token_pairs.pop(top_pair)
            
            iter_count += 1
            print(f'Iter {iter_count}, token added {top_pair}')
        
        # Sort vocab by string len, this will fasten lookup
        self._vocab = list(self._vocab)
        self._vocab = sorted(self._vocab, key = lambda item: len(item), reverse = True)
        print(f'Nbr of iteration {iter_count}, {round((time.time() - time_start)/iter_count, 5)}s per iter')
    
    def build_vocab(self, text_path: List[str], vocab_size: int, vocab_path: str):
        """
        Build vocab from a number of text files. Make sure that each sentence has its own line.
        But better use nltk to split sentences.
        End result is exported into .txt file.
        """
        # Build the word dict first
        print('Building word list')
        for p in text_path:
            with open(p, 'r') as f:
                data_raw = f.read().split('\n')
                data = []
                for d in data_raw:
                    sents = sent_tokenize(d, language = 'english')
                    data.extend(sents)
            self._build_word_dict(data, TOKEN_ENDWORD, TOKEN_CAP)
        
        self._build_vocab(vocab_size = vocab_size)
        self._to_vocab_file(vocab_path = vocab_path)

    def encode(self, text: str, debug = False) -> List[int]:
        words = self._preprocess_text(text)
        tokens, ids = self._tokenize([''.join([w for w in word]) for word in words])
        if debug:
            print(tokens)
        return ids

    def encode_file(self, input_path: str, output_path: str):
        with open(input_path, 'r') as f:
            data_raw = f.read().split('\n')
            data = []
            for d in data_raw:
                sents = sent_tokenize(d, language = 'english')
                data.extend(sents)
            
            output = []
            for sent in data:
                ids = self.encode(sent)
                output.append(ids)
        
        with open(output_path, 'wb') as f:
            pkl.dump(output, f, pkl.HIGHEST_PROTOCOL)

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