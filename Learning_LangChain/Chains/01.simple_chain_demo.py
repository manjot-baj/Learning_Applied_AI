from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.1)

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}", input_variables=["topic"]
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"topic": "cricket"})

chain.get_graph().print_ascii()

print(result)

# Output
"""
1. **Cricket is one of the world’s oldest team sports**—its origins can be traced to 16th-century England.

2. **A Test match can last up to five days**, with teams playing two innings each and scheduled breaks for lunch and tea.

3. **The longest recorded Test match lasted 12 days**—the 1939 “ timeless Test” between England and South Africa, which ended in a draw because England had to catch its ship home.

4. **The cricket pitch is exactly 22 yards long**—the same as one “chain,” an old English unit of measurement.

5. **Cricket has three main international formats:** Test cricket, One Day Internationals (usually 50 overs per side), and Twenty20 cricket (20 overs per side).
"""
