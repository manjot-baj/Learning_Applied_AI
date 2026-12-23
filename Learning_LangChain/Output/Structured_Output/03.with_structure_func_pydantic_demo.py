from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal
from pydantic import BaseModel, Field

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0)


# schema
class Review(BaseModel):
    key_themes: list[str] = Field(
        description="Write down all the key themes discussed in the review in a list"
    )
    summary: str = Field(description="A breif summary of the review")
    sentiment: Literal["pos", "neg"] = Field(
        description="Return sentiment of the review either negative, positive or Neutral"
    )
    pros: list[str] | None = Field(
        default=None, description="Wrte down all the pros inside the list"
    )
    cons: list[str] | None = Field(
        default=None, description="Wrte down all the cons inside the list"
    )
    name: str | None = Field(default=None, description="Wrte the name of the reviewer")


sturctured_model = model.with_structured_output(Review)

review = """
I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by Nitish Singh
"""

result = sturctured_model.invoke(review)

print(dict(result))

# Output
{
    "key_themes": [
        "Performance and gaming",
        "Battery life and fast charging",
        "S-Pen functionality",
        "Camera quality, night mode, and zoom",
        "Device size and weight",
        "One UI bloatware",
        "Price and value",
    ],
    "summary": "Nitish Singh praises the Galaxy S24 Ultra for its exceptional performance, long battery life, fast charging, versatile camera, and useful S-Pen. However, the phone is heavy and large, includes unwanted Samsung apps, and has a high $1,300 price tag. Camera quality also declines beyond 30x zoom.",
    "sentiment": "pos",
    "pros": [
        "Insanely powerful Snapdragon 8 Gen 3 processor for gaming, multitasking, and productivity",
        "Stunning 200MP camera with excellent low-light performance",
        "Strong zoom capabilities, particularly up to 30x",
        "Long-lasting 5000mAh battery",
        "Convenient 45W fast charging",
        "Useful S-Pen support for note-taking and sketches",
    ],
    "cons": [
        "Large and heavy design makes one-handed use uncomfortable",
        "One UI includes bloatware and redundant Samsung apps",
        "High $1,300 price tag",
        "Image quality drops beyond 30x zoom",
    ],
    "name": "Nitish Singh",
}
