from time import time

def timeit(func):
    time_start = time()
    for i in range(N):
        func()
    time_end = time()
    print(f'Run {N} times in {time_end - time_start}, {(time_end - time_start)/N}s/iter')

N = 1000

@timeit
def test_lookup_string():
    s = 'abcdefghij'
    'def' in s

@timeit
def test_lookup_list():
    s = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']
    ['d', 'e', 'f'] in s

@timeit
def test_lookup_tuple():
    s = ('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j')
    ('d', 'e', 'f') in s

@timeit
def test_lookup_dict():
    s = {'a': None, 'b': None, 'c': None, 'd': None, 'e': None, 'f': None, 'g': None, 'h': None, 'i': None, 'j': None}
    s['d']

@timeit
def test_pop_list():
    s = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']
    i = s.index('d')
    s.pop(i)

@timeit
def test_pop_list_1():
    s = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']
    i = s.index('d')
    output = []
    for index, j in enumerate(s):
        if index == i:
            continue
        output.append(j)


@timeit
def test_pop_dict():
    s = {'a': None, 'b': None, 'c': None, 'd': None, 'e': None, 'f': None, 'g': None, 'h': None, 'i': None, 'j': None}
    s.pop('d')

@timeit
def join_list():
    l = [str(i) for i in range(10000)]
    ''.join(l[0:2])

@timeit
def join_list_1():
    l = [str(i) for i in range(10000)]

    l[0] + l[1]