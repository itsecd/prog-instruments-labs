from dataclasses import dataclass


@dataclass
class User:
    id: int
    name: str
    email: str | None = None

    def rename(self, new_name: str) -> "User":
        self.name = new_name
        return self

def find_user(users: list[User], user_id: int) -> User | None:
    for u in users:
        if u.id == user_id:
            return u
    return None
