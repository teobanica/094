"""Small finite fields: prime fields F_p and F_4, with elements stored as integers.

In F_4 the integers 0, 1, 2, 3 stand for 0, 1, t, t+1, where t^2 = t+1.
"""


class Field:
    def __init__(self, size):
        self.size = size
        if size == 4:
            self.char = 2
            self._mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
        else:
            self.char = size

    def add(self, a, b):
        return a ^ b if self.size == 4 else (a + b) % self.size

    def neg(self, a):
        return a if self.size == 4 else (-a) % self.size

    def sub(self, a, b):
        return self.add(a, self.neg(b))

    def mul(self, a, b):
        return self._mul[a][b] if self.size == 4 else a * b % self.size

    def inv(self, a):
        assert a
        if self.size == 4:
            return next(b for b in range(1, 4) if self._mul[a][b] == 1)
        return pow(a, self.size - 2, self.size)

    def of_int(self, n):
        """Image of an integer in the field."""
        return n % 2 if self.size == 4 else n % self.size

    def elements(self):
        return range(self.size)
