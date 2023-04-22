from Tokenizer import BytePair

path = 'data/the_adventure_of_sherlock_holmes_cleaned.txt'

encoder = BytePair()
encoder.build_vocab([path], 5000, 'test_vocab.txt')
