"""Library service with structured logging on all key events."""
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from logging_config import setup_logging

logger = logging.getLogger(__name__)


@dataclass
class Book:
    isbn: str
    title: str
    author: str
    copies_total: int
    copies_available: int


@dataclass
class Member:
    member_id: str
    name: str
    email: str
    active_loans: list[str] = field(default_factory=list)
    is_blocked: bool = False


@dataclass
class Loan:
    loan_id: str
    isbn: str
    member_id: str
    issued_at: datetime
    due_at: datetime
    returned_at: Optional[datetime] = None


class LibraryService:
    def __init__(self, loan_period_days: int = 14, max_loans_per_member: int = 3):
        self.books: dict[str, Book] = {}
        self.members: dict[str, Member] = {}
        self.loans: dict[str, Loan] = {}
        self.loan_period_days = loan_period_days
        self.max_loans_per_member = max_loans_per_member
        self._loan_counter = 0
        logger.info(
            "LibraryService initialized: loan_period_days=%d max_loans_per_member=%d",
            loan_period_days, max_loans_per_member,
        )

    def add_book(self, isbn: str, title: str, author: str, copies: int) -> Book:
        if copies <= 0:
            logger.warning("Attempt to add book with non-positive copies: isbn=%s copies=%d", isbn, copies)
            raise ValueError("copies must be positive")
        if isbn in self.books:
            self.books[isbn].copies_total += copies
            self.books[isbn].copies_available += copies
            logger.info("Book stock increased: isbn=%s title='%s' added_copies=%d total=%d",
                        isbn, title, copies, self.books[isbn].copies_total)
            return self.books[isbn]
        book = Book(isbn, title, author, copies, copies)
        self.books[isbn] = book
        logger.info("Book added: isbn=%s title='%s' author='%s' copies=%d", isbn, title, author, copies)
        return book

    def register_member(self, member_id: str, name: str, email: str) -> Member:
        if member_id in self.members:
            logger.error("Member registration failed: member_id=%s already exists", member_id)
            raise ValueError(f"Member {member_id} already exists")
        member = Member(member_id, name, email)
        self.members[member_id] = member
        logger.info("Member registered: member_id=%s name='%s'", member_id, name)
        return member

    def block_member(self, member_id: str) -> None:
        member = self.members.get(member_id)
        if member is None:
            logger.error("Block member failed: unknown member_id=%s", member_id)
            raise KeyError(f"Unknown member {member_id}")
        member.is_blocked = True
        logger.warning("Member blocked: member_id=%s", member_id)

    def issue_loan(self, isbn: str, member_id: str) -> Loan:
        logger.debug("Issue loan requested: isbn=%s member_id=%s", isbn, member_id)
        book = self.books.get(isbn)
        if book is None:
            logger.error("Loan failed: unknown book isbn=%s member_id=%s", isbn, member_id)
            raise KeyError(f"Unknown book {isbn}")
        member = self.members.get(member_id)
        if member is None:
            logger.error("Loan failed: unknown member member_id=%s isbn=%s", member_id, isbn)
            raise KeyError(f"Unknown member {member_id}")
        if member.is_blocked:
            logger.warning("Loan rejected: member_id=%s is blocked isbn=%s", member_id, isbn)
            raise PermissionError(f"Member {member_id} is blocked")
        if len(member.active_loans) >= self.max_loans_per_member:
            logger.warning("Loan rejected: member_id=%s reached limit=%d", member_id, self.max_loans_per_member)
            raise PermissionError(f"Member {member_id} reached loan limit")
        if book.copies_available <= 0:
            logger.warning("Loan rejected: no copies available isbn=%s member_id=%s", isbn, member_id)
            raise RuntimeError(f"No copies available for {isbn}")

        self._loan_counter += 1
        loan_id = f"L{self._loan_counter:06d}"
        now = datetime.now()
        loan = Loan(loan_id, isbn, member_id, now, now + timedelta(days=self.loan_period_days))
        self.loans[loan_id] = loan
        member.active_loans.append(loan_id)
        book.copies_available -= 1
        logger.info("Loan issued: loan_id=%s isbn=%s member_id=%s due_at=%s available_left=%d",
                    loan_id, isbn, member_id, loan.due_at.isoformat(), book.copies_available)
        return loan

    def return_loan(self, loan_id: str) -> Loan:
        loan = self.loans.get(loan_id)
        if loan is None:
            logger.error("Return failed: unknown loan_id=%s", loan_id)
            raise KeyError(f"Unknown loan {loan_id}")
        if loan.returned_at is not None:
            logger.warning("Return rejected: loan_id=%s already returned at %s", loan_id, loan.returned_at.isoformat())
            raise RuntimeError(f"Loan {loan_id} already returned")
        loan.returned_at = datetime.now()
        member = self.members[loan.member_id]
        member.active_loans.remove(loan_id)
        book = self.books[loan.isbn]
        book.copies_available += 1
        logger.info("Loan returned: loan_id=%s isbn=%s member_id=%s available=%d",
                    loan_id, loan.isbn, loan.member_id, book.copies_available)
        return loan

    def find_overdue_loans(self, now: Optional[datetime] = None) -> list[Loan]:
        now = now or datetime.now()
        overdue = [l for l in self.loans.values() if l.returned_at is None and l.due_at < now]
        logger.info("Overdue scan completed: count=%d", len(overdue))
        for loan in overdue:
            logger.warning("Overdue loan detected: loan_id=%s member_id=%s due_at=%s",
                           loan.loan_id, loan.member_id, loan.due_at.isoformat())
        return overdue

    def search_books(self, query: str) -> list[Book]:
        q = query.lower().strip()
        if not q:
            logger.debug("Empty search query ignored")
            return []
        result = [b for b in self.books.values()
                  if q in b.title.lower() or q in b.author.lower() or q in b.isbn]
        logger.debug("Search query='%s' returned %d results", query, len(result))
        return result

    def stats(self) -> dict:
        total_copies = sum(b.copies_total for b in self.books.values())
        available = sum(b.copies_available for b in self.books.values())
        active = sum(1 for l in self.loans.values() if l.returned_at is None)
        data = {"books": len(self.books), "members": len(self.members),
                "total_copies": total_copies, "available_copies": available,
                "active_loans": active}
        logger.debug("Statistics computed: %s", data)
        return data


def demo() -> None:
    service = LibraryService()
    service.add_book("978-3-16-148410-0", "Clean Code", "Robert Martin", 2)
    service.add_book("978-0-13-235088-4", "The Pragmatic Programmer", "Hunt & Thomas", 1)
    service.register_member("M001", "Alice Ivanova", "alice@example.com")
    service.register_member("M002", "Bob Petrov", "bob@example.com")
    loan = service.issue_loan("978-3-16-148410-0", "M001")
    service.return_loan(loan.loan_id)
    service.find_overdue_loans()
    service.search_books("clean")
    service.stats()


if __name__ == "__main__":
    setup_logging()
    logger.info("Application started")
    try:
        demo()
    except Exception:
        logger.critical("Application terminated with unhandled error", exc_info=True)
    else:
        logger.info("Application finished successfully")
