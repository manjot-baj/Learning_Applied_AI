from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Optional, Literal

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0, max_tokens=10)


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
        "Snapdragon 8 Gen 3 processor",
        "5000mAh battery",
        "45w fast charging",
        "S-Pen integration",
        "200MP camera",
        "night mode",
        "100x zoom",
        "30x zoom",
        "weight and size",
        "One UI",
        "bloatware",
        "$1,300 price tag",
    ],
    "summary": "Nitish Singh's review of the Samsung Galaxy S24 Ultra highlights the powerhouse performance, exceptional camera capabilities, and unique S-Pen integration. The device's fast processor, long battery life, and impressive camera features stoodout positively. However, Nitish mentioned concerns about the device's weight, bloatware in Samsung's One UI, and the high price tag.",
    "sentiment": "pos",
    "pros": [
        "Insanely powerful processor (great for gaming and productivity)",
        "Stunning 200MP camera with incredible zoom capabilities",
        "Long battery life with fast charging",
        "S-Pen support is unique and useful",
    ],
    "cons": [
        "Weight and size makeone-handed use uncomfortable",
        "Bloatware in Samsung's One UI",
        "High price tag",
    ],
    "name": "Nitish Singh",
}
