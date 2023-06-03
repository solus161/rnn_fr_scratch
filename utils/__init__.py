import subprocess

def line_count(file_path: str, header = 0):
    """
    Return the number of line in a text file, minus header if any.
    """
    output = subprocess.run(f'wc -l {file_path}', shell = True, stdout = subprocess.PIPE)
    output = int(output.stdout.decode('utf-8').split(' ')[0])
    return output