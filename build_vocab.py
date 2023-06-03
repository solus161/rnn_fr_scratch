from Tokenizer import BytePair

path = 'data/the_adventure_of_sherlock_holmes_cleaned.txt'

encoder = BytePair()
encoder.build_vocab([path], 8000, 'vocab.txt')