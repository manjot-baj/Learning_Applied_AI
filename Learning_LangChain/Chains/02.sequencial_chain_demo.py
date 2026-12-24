from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.5)

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}", input_variables=["topic"]
)

prompt2 = PromptTemplate(
    template="Generate a 5 pointer summary from the following text \n {text}",
    input_variables=["text"],
)

parser = StrOutputParser()

chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({"topic": "Unemployment in India"})

print(result)

chain.get_graph().print_ascii()

# Output

"""
1. **Unemployment in India is multidimensional:** It includes open, seasonal, disguised and educated unemployment, as well as underemployment and informal work.

2. **Headline unemployment has declined:** PLFS data show the usual-status unemployment rate falling from about 6% in 2017–18 to around 3.2% in 2022–23 and 2023–24, though this does not fully reflect job quality or stability.

3. **Major groups continue to face difficulties:** Youth, graduates, women and rural workers experience higher unemployment, skill mismatches, seasonal work, limited opportunities and lower labour-force participation.

4. **Key causes include:** Rapid population growth, inadequate labour-intensive manufacturing, dependence on agriculture, skill gaps, regional disparities, informality, automation and economic shocks.

5. **Way forward:** India needs productive and secure jobs through labour-intensive industries, stronger vocational training and apprenticeships, support for small businesses, greater female employment, rural non-farm opportunities, social protection and improved labour-market data.


     +-------------+       
     | PromptInput |       
     +-------------+       
            *              
            *              
            *              
    +----------------+     
    | PromptTemplate |     
    +----------------+     
            *              
            *              
            *              
      +------------+       
      | ChatOpenAI |       
      +------------+       
            *              
            *              
            *              
   +-----------------+     
   | StrOutputParser |     
   +-----------------+     
            *              
            *              
            *              
+-----------------------+  
| StrOutputParserOutput |  
+-----------------------+  
            *              
            *              
            *              
    +----------------+     
    | PromptTemplate |     
    +----------------+     
            *              
            *              
            *              
      +------------+       
      | ChatOpenAI |       
      +------------+       
            *              
            *              
            *              
   +-----------------+     
   | StrOutputParser |     
   +-----------------+     
            *              
            *              
            *              
+-----------------------+  
| StrOutputParserOutput |  
+-----------------------+  
"""
