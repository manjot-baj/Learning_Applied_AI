from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0)


# schema
class Review(TypedDict):
    key_themes: Annotated[
        list[str], "Write down all the key themes discussed in the review in a list"
    ]
    summary: Annotated[str, "A breif summary of the review"]
    sentiment: Annotated[
        Literal["pos", "neg"],
        "Return sentiment of the review either negative, positive or Neutral",
    ]
    pros: Annotated[Optional[list[str]], "Wrte down all the pros inside the list"]
    cons: Annotated[Optional[list[str]], "Wrte down all the cons inside the list"]
    name: Annotated[Optional[str], "Wrte the name of the reviewer"]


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

print(result)

# output
{
    "key_themes": [
        "Performance",
        "Battery life and charging",
        "Camera quality and zoom",
        "S-Pen functionality",
        "Design and ergonomics",
        "Software bloatware",
        "Price",
    ],
    "summary": "The Samsung Galaxy S24 Ultra is praised as a powerful flagship with excellent gaming and multitasking performance, long battery life, fast charging, a highly capable 200MP camera, and useful S-Pen integration. Its main drawbacks are its large, heavy design, One UI bloatware, and high $1,300 price. Zoom is impressive up to around 30x, but image quality declines beyond that.",
    "sentiment": "pos",
    "pros": [
        "Extremely powerful Snapdragon 8 Gen 3 processor",
        "Strong performance for gaming, multitasking, and photo editing",
        "Long-lasting 5000mAh battery",
        "Convenient 45W fast charging",
        "Impressive 200MP camera and low-light photography",
        "Effective zoom for distant subjects, particularly up to 30x",
        "Useful S-Pen support for notes and sketches",
    ],
    "cons": [
        "Large and heavy, making one-handed use uncomfortable",
        "One UI includes unnecessary duplicate Samsung apps and bloatware",
        "Very expensive at $1,300",
        "Zoom quality decreases beyond 30x",
        "S-Pen may be underused by some owners",
    ],
    "name": "Nitish Singh",
}
