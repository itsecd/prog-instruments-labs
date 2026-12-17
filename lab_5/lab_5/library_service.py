"""Library service: manage books, members, loans, and returns."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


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

    def add_book(self, isbn: str, title: str, author: str, copies: int) -> Book:
        if isbn in self.books:
            self.books[isbn].copies_total += copies
            self.books[isbn].copies_available += copies
            return self.books[isbn]
        book = Book(isbn, title, author, copies, copies)
        self.books[isbn] = book
        return book

    def register_member(self, member_id: str, name: str, email: str) -> Member:
        if member_id in self.members:
            raise ValueError(f"Member {member_id} already exists")
        member = Member(member_id, name, email)
        self.members[member_id] = member
        return member

    def block_member(self, member_id: str) -> None:
        member = self.members.get(member_id)
        if member is None:
            raise KeyError(f"Unknown member {member_id}")
        member.is_blocked = True

    def issue_loan(self, isbn: str, member_id: str) -> Loan:
        book = self.books.get(isbn)
        if book is None:
            raise KeyError(f"Unknown book {isbn}")
        member = self.members.get(member_id)
        if member is None:
            raise KeyError(f"Unknown member {member_id}")
        if member.is_blocked:
            raise PermissionError(f"Member {member_id} is blocked")
        if len(member.active_loans) >= self.max_loans_per_member:
            raise PermissionError(f"Member {member_id} reached loan limit")
        if book.copies_available <= 0:
            raise RuntimeError(f"No copies available for {isbn}")

        self._loan_counter += 1
        loan_id = f"L{self._loan_counter:06d}"
        now = datetime.now()
        loan = Loan(loan_id, isbn, member_id, now, now + timedelta(days=self.loan_period_days))
        self.loans[loan_id] = loan
        member.active_loans.append(loan_id)
        book.copies_available -= 1
        return loan

    def return_loan(self, loan_id: str) -> Loan:
        loan = self.loans.get(loan_id)
        if loan is None:
            raise KeyError(f"Unknown loan {loan_id}")
        if loan.returned_at is not None:
            raise RuntimeError(f"Loan {loan_id} already returned")
        loan.returned_at = datetime.now()
        member = self.members[loan.member_id]
        member.active_loans.remove(loan_id)
        book = self.books[loan.isbn]
        book.copies_available += 1
        return loan

    def find_overdue_loans(self, now: Optional[datetime] = None) -> list[Loan]:
        now = now or datetime.now()
        overdue = []
        for loan in self.loans.values():
            if loan.returned_at is None and loan.due_at < now:
                overdue.append(loan)
        return overdue

    def search_books(self, query: str) -> list[Book]:
        q = query.lower().strip()
        if not q:
            return []
        result = []
        for book in self.books.values():
            if q in book.title.lower() or q in book.author.lower() or q in book.isbn:
                result.append(book)
        return result

    def member_history(self, member_id: str) -> list[Loan]:
        member = self.members.get(member_id)
        if member is None:
            raise KeyError(f"Unknown member {member_id}")
        return [self.loans[lid] for lid in self.loans if self.loans[lid].member_id == member_id]

    def stats(self) -> dict:
        total_copies = sum(b.copies_total for b in self.books.values())
        available = sum(b.copies_available for b in self.books.values())
        active = sum(1 for l in self.loans.values() if l.returned_at is None)
        return {
            "books": len(self.books),
            "members": len(self.members),
            "total_copies": total_copies,
            "available_copies": available,
            "active_loans": active,
        }


def demo() -> None:
    service = LibraryService()
    service.add_book("978-3-16-148410-0", "Clean Code", "Robert Martin", 2)
    service.add_book("978-0-13-235088-4", "The Pragmatic Programmer", "Hunt & Thomas", 1)
    service.register_member("M001", "Alice Ivanova", "alice@example.com")
    service.register_member("M002", "Bob Petrov", "bob@example.com")
    loan = service.issue_loan("978-3-16-148410-0", "M001")
    print(f"Issued loan {loan.loan_id} due {loan.due_at}")
    service.return_loan(loan.loan_id)
    print(service.stats())


if __name__ == "__main__":
    demo()