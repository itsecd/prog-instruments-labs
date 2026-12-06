from collections import Counter

class Yahtzee:

    def __init__(self, d1, d2, d3, d4, d5):
        """
        takes the values of five dice and saves them as a list
        """
        self.dice = [d1, d2, d3, d4, d5]


    def ones(self) -> int:
        """
        counts the number of "1" and returns the number of points for them
        """
        return self.dice.count(1) * 1


    def twos(self) -> int:
        """
        counts the number of "2" and returns the number of points for them
        """
        return self.dice.count(2) * 2


    def threes(self) -> int:
        """
        counts the number of "3" and returns the number of points for them
        """
        return self.dice.count(3) * 3
    

    def fours(self) -> int:
        """
        counts the number of "4" and returns the number of points for them
        """
        return self.dice.count(4) * 4
    

    def fives(self) -> int:
        """
        counts the number of "5" and returns the number of points for them
        """
        return self.dice.count(5) * 5
    

    def sixes(self) -> int:
        """
        counts the number of "6" and returns the number of points for them
        """
        return self.dice.count(6) * 6


    def chance(self) -> int:
        """
        counts the chance - the sum of all the dice
        """
        return sum(self.dice)


    def yahtzee(self) -> int:
        """
        counts the yahtzee - return 50, if all cubes are the same, otherwise 0
        """
        return 50 if len(set(self.dice)) == 1 else 0
    
    
    def counter_quantity(self) -> Counter:
        """
        counts how many times each number has appeared on the dice
        """
        return Counter(self.dice)


    def find_pairs(self) -> list[int]:
        """
        makes a list of pairs of dice
        """
        counts = self.counter_quantity()

        pairs = []
        for number, count in counts.items():
            if count == 2: pairs.append(number)

        return pairs


    def score_pair(self) -> int:
        """
        looking for the biggest pair (which will give the most points), returns the sum of its points
        """
        pairs = self.find_pairs()
        return max(pairs) * 2 if pairs else 0

    
    def two_pair(self) -> int:
        """
        looking for two pairs and returns the sum of their points
        """
        pairs = self.find_pairs()
        return sum(pairs) * 2 if len(pairs) == 2 else 0 


    def n_of_a_kind(self, n: int) -> int:
        """
        looking for a three- (if n = 3)/four (if n = 4) of a kind, returns the sum of the points
        """
        counts = self.counter_quantity()

        for number, count in counts.items():
            if count == n:
                return number * n

        return 0


    def three_of_a_kind(self) -> int:
        """
        looking for a three of a kind (3 dice with the same value), returns the sum of the points
        """
        return self.n_of_a_kind(3)

    
    def four_of_a_kind(self) -> int:
        """
        looking for a four of a kind (4 dice with the same value), returns the sum of the points
        """
        return self.n_of_a_kind(4)
        

    @staticmethod
    def smallStraight( d1,  d2,  d3,  d4,  d5):
        tallies = [0]*6
        tallies[d1-1] += 1
        tallies[d2-1] += 1
        tallies[d3-1] += 1
        tallies[d4-1] += 1
        tallies[d5-1] += 1
        if (tallies[0] == 1 and
            tallies[1] == 1 and
            tallies[2] == 1 and
            tallies[3] == 1 and
            tallies[4] == 1):
            return 15
        return 0
    

    @staticmethod
    def largeStraight( d1,  d2,  d3,  d4,  d5):
        tallies = [0]*6
        tallies[d1-1] += 1
        tallies[d2-1] += 1
        tallies[d3-1] += 1
        tallies[d4-1] += 1
        tallies[d5-1] += 1
        if (tallies[1] == 1 and
            tallies[2] == 1 and
            tallies[3] == 1 and
            tallies[4] == 1
            and tallies[5] == 1):
            return 20
        return 0
    

    @staticmethod
    def fullHouse( d1,  d2,  d3,  d4,  d5):
        tallies = []
        _2 = False
        i = 0
        _2_at = 0
        _3 = False
        _3_at = 0

        tallies = [0]*6
        tallies[d1-1] += 1
        tallies[d2-1] += 1
        tallies[d3-1] += 1
        tallies[d4-1] += 1
        tallies[d5-1] += 1

        for i in range(6):
            if (tallies[i] == 2): 
                _2 = True
                _2_at = i+1
            

        for i in range(6):
            if (tallies[i] == 3): 
                _3 = True
                _3_at = i+1
            

        if (_2 and _3):
            return _2_at * 2 + _3_at * 3
        else:
            return 0
