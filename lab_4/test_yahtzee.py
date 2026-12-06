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
        assert Yahtzee(2, 3, 4, 5, 1).chance() == 15
        assert Yahtzee(3, 3, 4, 5, 1).chance() == 16


def test_yahtzee_scores_50():
        assert Yahtzee(4, 4, 4, 4, 4).yahtzee() == 50
        assert Yahtzee(6, 6, 6, 6, 6).yahtzee() == 50
        assert Yahtzee(6, 6, 6, 6, 3).yahtzee() == 0
  

def test_one_pair():
        assert Yahtzee(3, 4, 3, 5, 6).score_pair() == 6
        assert Yahtzee(5, 3, 3, 3, 5).score_pair() == 10
        assert Yahtzee(5, 3, 6, 6, 5).score_pair() == 12
  

def test_two_pair():
        assert Yahtzee(3, 3, 5, 4, 5).two_pair() == 16
        assert Yahtzee(3, 3, 5, 5, 5).two_pair() == 0
  

def test_three_of_a_kind():
        assert Yahtzee(3, 3, 3, 4, 5).three_of_a_kind() == 9
        assert Yahtzee(5, 3, 5, 4, 5).three_of_a_kind() == 15
        assert Yahtzee(3, 3, 3, 3, 5).three_of_a_kind() == 0
  

def test_four_of_a_kind():
        assert Yahtzee(3, 3, 3, 3, 5).four_of_a_kind() == 12
        assert Yahtzee(5, 5, 5, 4, 5).four_of_a_kind() == 20
        assert Yahtzee(3, 3, 3, 3, 3).four_of_a_kind() == 0
  

def test_small_straight():
        assert Yahtzee(1, 2, 3, 4, 5).small_straight() == 15
        assert Yahtzee(2, 3, 4, 5, 1).small_straight() == 15
        assert Yahtzee(1, 2, 2, 4, 5).small_straight() == 0
  

def test_large_straight():
        assert Yahtzee(6, 2, 3, 4, 5).large_straight() == 20
        assert Yahtzee(2, 3, 4, 5, 6).large_straight() == 20
        assert Yahtzee(1, 2, 2, 4, 5).large_straight() == 0
  

def test_full_house():
        assert Yahtzee(6, 2, 2, 2, 6).full_house() == 18
        assert Yahtzee(2, 3, 4, 5, 6).full_house() == 0
   
