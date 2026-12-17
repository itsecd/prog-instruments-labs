import logging
from logging.handlers import RotatingFileHandler
from collections import Counter

logger = logging.getLogger(__name__)

class Yahtzee:

  def __init__(self, d1, d2, d3, d4, d5):
    """
    takes the values of five dice and saves them as a list
    """
    self.dice = [d1, d2, d3, d4, d5]

    for d in self.dice:
      if d < 1 or d > 6:
        logger.error("Invalid die value: %d", d)
        raise ValueError("Dice values must be from 1 to 6")
          
    logger.debug("yahtzee object initialized with dice: %s", self.dice)

  
  def score_n(self, n: int) -> int:
    """
    counts the number of "n" (n = 1, ..., 6) and returns the number of points for them
    """
    logger.debug("score_n(n = %d) called, returning %d", n, self.dice.count(n) * n)
    return self.dice.count(n) * n


  def ones(self) -> int: 
    logger.debug("ones() called")
    return self.score_n(1)

  def twos(self) -> int: 
    logger.debug("twos() called")
    return self.score_n(2)

  def threes(self) -> int: 
    logger.debug("threes() called")
    return self.score_n(3)

  def fours(self) -> int: 
    logger.debug("fours() called")
    return self.score_n(4)

  def fives(self) -> int: 
    logger.debug("fives() called")
    return self.score_n(5)

  def sixes(self) -> int: 
    logger.debug("sixes() called")
    return self.score_n(6)


  def chance(self) -> int:
    """
    counts the chance - the sum of all the dice
    """
    logger.debug("chance() called, returning sum: %d", sum(self.dice))
    return sum(self.dice)


  def yahtzee(self) -> int:
    """
    counts the yahtzee - return 50, if all cubes are the same, otherwise 0
    """
    points = 50 if len(set(self.dice)) == 1 else 0
    logger.debug("yahtzee() called, returning points: %d", points)
    return points
  
  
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
    points = max(pairs) * 2 if pairs else 0
    logger.debug("score_pair() called, returning points: %d", points)
    return points

  
  def two_pair(self) -> int:
    """
    looking for two pairs and returns the sum of their points
    """
    pairs = self.find_pairs()
    points = sum(pairs) * 2 if len(pairs) == 2 else 0 
    logger.debug("two_pair() called, returning points: %d", points)
    return points


  def n_of_a_kind(self, n: int) -> int:
    """
    looking for a three- (if n = 3)/four (if n = 4) of a kind, returns the sum of the points
    """
    counts = self.counter_quantity()

    for number, count in counts.items():
      if count == n:
        logger.debug("n_of_a_kind() called for n = %d, returning points: %d", n, number * n)
        return number * n

    logger.debug("n_of_a_kind() called for n = %d, returning points: 0", n)
    return 0


  def three_of_a_kind(self) -> int:
    """
    looking for a three of a kind (3 dice with the same value), returns the sum of the points
    """
    logger.debug("three_of_a_kind() called")
    return self.n_of_a_kind(3)

  
  def four_of_a_kind(self) -> int:
    """
    looking for a four of a kind (4 dice with the same value), returns the sum of the points
    """
    logger.debug("four_of_a_kind() called")
    return self.n_of_a_kind(4)
    

  def small_straight(self) -> int:
    """
    looking for a small straight (1, 2, 3, 4, 5), returns 15 points
    """
    points = 15 if sorted(self.dice) == [1, 2, 3, 4, 5] else 0
    logger.debug("small_straight() called, returning points: %d", points)
    return points


  def large_straight(self) -> int:
    """
    looking for a large straight (2, 3, 4, 5, 6), returns 20 points
    """
    points = 20 if sorted(self.dice) == [2, 3, 4, 5, 6] else 0
    logger.debug("large_straight() called, returning points: %d", points)
    return points
  

  def full_house(self) -> int:
    """
    looking for a full house (three of a kind + pair), returns of the points
    """
    counts = self.counter_quantity()

    if sorted(counts.values()) == [2, 3]:
      points = sum(self.dice)
      logger.debug("full_house() called, returning points: %d", points)
      return points

    logger.debug("full_house() called, no full house combination, returning points: 0")
    return 0


def setup_logging() -> None:
  """
  configures logging to console and to file
  """
  fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
  root_logger = logging.getLogger()
  root_logger.setLevel(logging.DEBUG)

  console_handler = logging.StreamHandler()
  console_handler.setLevel(logging.DEBUG)
  console_handler.setFormatter(fmt)
  root_logger.addHandler(console_handler)

  file_handler = RotatingFileHandler("yahtzee.log", maxBytes = 5_000_000, backupCount = 5, encoding = "utf-8")
  file_handler.setLevel(logging.DEBUG)
  file_handler.setFormatter(fmt)
  root_logger.addHandler(file_handler)


def main():
  setup_logging()
  logger.info("The scoring in the Yahtzee game started")

  try:
    turn1 = Yahtzee(2, 3, 4, 4, 6)
    print(f"ones score: {turn1.ones()}")
    print(f"twos score: {turn1.twos()}")
    print(f"threes score: {turn1.threes()}")
    print(f"fours score: {turn1.fours()}")
    print(f"fives score: {turn1.fives()}")
    print(f"sixes score: {turn1.sixes()}")
    print(f"chance score: {turn1.chance()}")
    print(f"largest pair score: {turn1.score_pair()}")
    print(f"two pairs score: {turn1.two_pair()}")

    turn2 = Yahtzee(6, 6, 6, 6, 6)
    print(f"yahtzee score: {turn2.yahtzee()}")

    turn3 = Yahtzee(4, 4, 2, 1, 4)
    print(f"three of a kind: {turn3.three_of_a_kind()}")
    print(f"four of a kind: {turn3.four_of_a_kind()}")

    turn4 = Yahtzee(2, 3, 4, 5, 6)
    print(f"large straight score: {turn4.large_straight()}")

    turn5 = Yahtzee(1, 2, 3, 4, 5)
    print(f"small straight score: {turn5.small_straight()}")

    turn6 = Yahtzee(3, 3, 5, 5, 5)
    print(f"full house score: {turn6.full_house()}")

    turn7 = Yahtzee(1, 2, 9, 4, 5)
  except ValueError as error:
    logger.warning("Caught expected validation error: %s", error)
  except Exception:
    logger.exception("Unexpected error occurred in main")

  logger.info("The scoring in the Yahtzee game finished")

if __name__ == "__main__":
  main()