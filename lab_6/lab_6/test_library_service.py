"""Unit tests for LibraryService."""
import pytest
from datetime import timedelta
from library_service import LibraryService


# ---------- Basic tests (5) ----------

def test_add_book_new():
    """Adding a new book: stock is correct."""
    svc = LibraryService()
    book = svc.add_book("ISBN-1", "Clean Code", "Robert Martin", 2)
    assert book.copies_total == 2
    assert book.copies_available == 2
    assert "ISBN-1" in svc.books


def test_add_book_existing_increases_stock():
    """Adding the same ISBN again increases the stock."""
    svc = LibraryService()
    svc.add_book("ISBN-1", "Clean Code", "Robert Martin", 2)
    book = svc.add_book("ISBN-1", "Clean Code", "Robert Martin", 3)
    assert book.copies_total == 5
    assert book.copies_available == 5


def test_register_member_duplicate_raises():
    """Registering the same member_id twice raises ValueError."""
    svc = LibraryService()
    svc.register_member("M001", "Alice", "alice@example.com")
    with pytest.raises(ValueError, match="already exists"):
        svc.register_member("M001", "Alice", "alice@example.com")


def test_issue_loan_success():
    """Successful loan: loan_id is assigned, stock is decremented, member is updated."""
    svc = LibraryService()
    svc.add_book("ISBN-1", "Clean Code", "Robert Martin", 1)
    svc.register_member("M001", "Alice", "alice@example.com")
    loan = svc.issue_loan("ISBN-1", "M001")
    assert loan.loan_id == "L000001"
    assert loan.isbn == "ISBN-1"
    assert loan.member_id == "M001"
    assert svc.books["ISBN-1"].copies_available == 0
    assert "L000001" in svc.members["M001"].active_loans


def test_return_loan_success():
    """Successful return: stock is restored and the loan is removed from active_loans."""
    svc = LibraryService()
    svc.add_book("ISBN-1", "Clean Code", "Robert Martin", 1)
    svc.register_member("M001", "Alice", "alice@example.com")
    loan = svc.issue_loan("ISBN-1", "M001")
    returned = svc.return_loan(loan.loan_id)
    assert returned.returned_at is not None
    assert svc.books["ISBN-1"].copies_available == 1
    assert loan.loan_id not in svc.members["M001"].active_loans


# ---------- Parametrized test (1 function, 5 scenarios) ----------

@pytest.mark.parametrize("setup, isbn, member_id, exc_type, match", [
    # Unknown book
    (lambda s: s.register_member("M001", "A", "a@e.com"),
     "NO-SUCH", "M001", KeyError, "Unknown book"),
    # Unknown member
    (lambda s: s.add_book("ISBN-1", "T", "A", 1),
     "ISBN-1", "NO-SUCH", KeyError, "Unknown member"),
    # Member is blocked
    (lambda s: (s.add_book("ISBN-1", "T", "A", 1),
                s.register_member("M001", "A", "a@e.com"),
                s.block_member("M001")),
     "ISBN-1", "M001", PermissionError, "blocked"),
    # Member reached the loan limit
    (lambda s: (s.add_book("ISBN-1", "T", "A", 4),
                s.register_member("M001", "A", "a@e.com"),
                [s.issue_loan("ISBN-1", "M001") for _ in range(3)]),
     "ISBN-1", "M001", PermissionError, "limit"),
    # No copies available
    (lambda s: (s.add_book("ISBN-1", "T", "A", 1),
                s.register_member("M001", "A", "a@e.com"),
                s.register_member("M002", "B", "b@e.com"),
                s.issue_loan("ISBN-1", "M001")),
     "ISBN-1", "M002", RuntimeError, "No copies available"),
])
def test_issue_loan_failures(setup, isbn, member_id, exc_type, match):
    """Parametrized test: 5 failure scenarios for issuing a loan."""
    svc = LibraryService()
    setup(svc)
    with pytest.raises(exc_type, match=match):
        svc.issue_loan(isbn, member_id)


# ---------- Time-injection test (isolated from system clock) ----------

def test_find_overdue_loans_uses_injected_now():
    """Overdue check with an explicit `now`, independent of the system clock."""
    svc = LibraryService(loan_period_days=1)
    svc.add_book("ISBN-1", "T", "A", 1)
    svc.register_member("M001", "A", "a@e.com")
    loan = svc.issue_loan("ISBN-1", "M001")
    future = loan.due_at + timedelta(seconds=1)
    overdue = svc.find_overdue_loans(now=future)
    assert len(overdue) == 1
    assert overdue[0].loan_id == loan.loan_id


# ---------- Search and stats (2 tests) ----------

def test_search_books_matches_title_and_author():
    """Search matches title and author, case-insensitive."""
    svc = LibraryService()
    svc.add_book("ISBN-1", "Clean Code", "Robert Martin", 1)
    svc.add_book("ISBN-2", "Pragmatic Programmer", "Hunt & Thomas", 1)
    assert len(svc.search_books("clean")) == 1
    assert len(svc.search_books("thomas")) == 1
    assert len(svc.search_books("")) == 0


def test_stats_returns_correct_counts():
    """Stats: books, members, available copies, active loans."""
    svc = LibraryService()
    svc.add_book("ISBN-1", "T1", "A1", 2)
    svc.add_book("ISBN-2", "T2", "A2", 1)
    svc.register_member("M001", "Alice", "a@e.com")
    svc.issue_loan("ISBN-1", "M001")
    stats = svc.stats()
    assert stats["books"] == 2
    assert stats["members"] == 1
    assert stats["total_copies"] == 3
    assert stats["available_copies"] == 2
    assert stats["active_loans"] == 1
