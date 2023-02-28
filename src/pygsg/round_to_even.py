from numpy import floor


def round_to_even(num):
    num = floor(num)
    return num + num % 2
