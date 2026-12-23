from typing import Optional

from pydantic import BaseModel, EmailStr, Field


class Student(BaseModel):
    name: str = "John Doe"
    # age: Optional[int] = None # Old
    age: int | None = None  # New
    email: EmailStr | None = None
    cgpa: float = Field(
        gt=0, lt=10, default=5, description="A decimal value represents student's cgpa"
    )


new_student = {}

student = Student(**new_student)

print(student.model_dump_json())
