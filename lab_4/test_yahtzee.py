from yahtzee import Yahtzee

# These unit tests can be run using the py.test framework
# available from http://pytest.org/

def test_ones():
        assert Yahtzee(1, 2, 3, 4, 5).ones() == 1
        assert Yahtzee(1, 2, 1, 4, 5).ones() == 2
        assert Yahtzee(6, 2, 2, 4, 5).ones() == 0
        assert Yahtzee(1, 2, 1, 1, 1).ones() == 4
  

def test_twos():
        assert Yahtzee(1, 2, 3, 2, 6).twos() == 4
        assert Yahtzee(2, 2, 2, 2, 2).twos() == 10
  

def test_threes():
        assert Yahtzee(1, 2, 3, 2, 3).threes() == 6
        assert Yahtzee(2, 3, 3, 3, 3).threes() == 12
  

def test_fours():
        assert Yahtzee(4, 4, 4, 5, 5).fours() == 12
        assert Yahtzee(4, 4, 5, 5, 5).fours() == 8
        assert Yahtzee(4, 5, 5, 5, 5).fours() == 4
  

def test_fives():
        assert Yahtzee(4, 4, 4, 5, 5).fives() == 10
        assert Yahtzee(4, 4, 5, 5, 5).fives() == 15
        assert Yahtzee(4, 5, 5, 5, 5).fives() == 20
  

def test_sixes():
        assert Yahtzee(4, 4, 4, 5, 5).sixes() == 0
        assert Yahtzee(4, 4, 6, 5, 5).sixes() == 6
        assert Yahtzee(6, 5, 6, 6, 5).sixes() == 18


def test_chance_scores_sum_of_all_dice():
        expected = 15
        actual = Yahtzee.chance(2,3,4,5,1)
        assert expected == actual
        assert 16 == Yahtzee.chance(3,3,4,5,1)
  

def test_yahtzee_scores_50():
        expected = 50
        actual = Yahtzee.yahtzee([4,4,4,4,4])
        assert expected == actual
        assert 50 == Yahtzee.yahtzee([6,6,6,6,6])
        assert 0 == Yahtzee.yahtzee([6,6,6,6,3])
  

def test_one_pair():
        assert 6 == Yahtzee.score_pair(3,4,3,5,6)
        assert 10 == Yahtzee.score_pair(5,3,3,3,5)
        assert 12 == Yahtzee.score_pair(5,3,6,6,5)
  

def test_two_Pair():
        assert 16 == Yahtzee.two_pair(3,3,5,4,5)
        assert 0 == Yahtzee.two_pair(3,3,5,5,5)
  

def test_three_of_a_kind():
        assert 9 == Yahtzee.three_of_a_kind(3,3,3,4,5)
        assert 15 == Yahtzee.three_of_a_kind(5,3,5,4,5)
        assert 0 == Yahtzee.three_of_a_kind(3,3,3,3,5)
  

def test_four_of_a_knd():
        assert 12 == Yahtzee.four_of_a_kind(3,3,3,3,5)
        assert 20 == Yahtzee.four_of_a_kind(5,5,5,4,5)
        assert 0 == Yahtzee.three_of_a_kind(3,3,3,3,3)
  

def test_smallStraight():
        assert 15 == Yahtzee.smallStraight(1,2,3,4,5)
        assert 15 == Yahtzee.smallStraight(2,3,4,5,1)
        assert 0 == Yahtzee.smallStraight(1,2,2,4,5)
  

def test_largeStraight():
        assert 20 == Yahtzee.largeStraight(6,2,3,4,5)
        assert 20 == Yahtzee.largeStraight(2,3,4,5,6)
        assert 0 == Yahtzee.largeStraight(1,2,2,4,5)
  

def test_fullHouse():
        assert 18 == Yahtzee.fullHouse(6,2,2,2,6)
        assert 0 == Yahtzee.fullHouse(2,3,4,5,6)
   
