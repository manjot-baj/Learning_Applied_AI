from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_classic.schema.runnable import RunnableParallel

load_dotenv()

model = ChatOpenAI(model="gpt-5.6-luna", temperature=0.1)

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text \n {text}",
    input_variables=["text"],
)

prompt2 = PromptTemplate(
    template="Generate 5 short question answers from the following text \n {text}",
    input_variables=["text"],
)

prompt3 = PromptTemplate(
    template="Merge the provided notes and quiz into a single document \n notes -> {notes} and quiz -> {quiz}",
    input_variables=["notes", "quiz"],
)

parser = StrOutputParser()

notes_chain = prompt1 | model | parser
quiz_chain = prompt2 | model | parser
merge_chain = prompt3 | model | parser

parallel_chain = RunnableParallel({"notes": notes_chain, "quiz": quiz_chain})

main_chain = parallel_chain | merge_chain

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.
"""

result = main_chain.invoke({"text": text})

print(result)

main_chain.get_graph().print_ascii()

# Output
"""
# Support Vector Machines (SVMs)

## Overview

Support Vector Machines (SVMs) are supervised learning methods used for:

- Classification
- Regression
- Outlier detection

## Advantages

- Work well with high-dimensional data.
- Remain effective when the number of features exceeds the number of samples.
- Use support vectors, making them memory efficient.
- Support different kernel functions.
- Allow custom kernels.

### Support Vectors

Support vectors are the training points used in the decision function. They determine the position of the decision boundary or regression function.

## Disadvantages

- There is a high risk of overfitting when the number of features greatly exceeds the number of samples.
- Choosing the appropriate kernel and regularization term is important.
- SVMs do not directly provide probability estimates.
- Probability estimates require costly five-fold cross-validation.

## Data Support

Scikit-learn SVMs support:

- Dense NumPy arrays
- Sparse SciPy matrices

For sparse prediction, the model must be trained using sparse data.

### Recommended Data Formats

For best performance:

- **Dense data:** C-ordered `numpy.ndarray` with `float64` data type
- **Sparse data:** `scipy.sparse.csr_matrix` with `float64` data type

## Review Questions

1. **What are SVMs used for?**  
   SVMs are used for classification, regression, and outlier detection.

2. **Are SVMs effective in high-dimensional spaces?**  
   Yes. They are effective even when the number of dimensions exceeds the number of samples.

3. **What are support vectors?**  
   Support vectors are training points used in the decision function.

4. **What is one disadvantage of SVMs?**  
   SVMs do not directly provide probability estimates.

5. **What types of data can scikit-learn SVMs support?**  
   They support both dense and sparse data.


            +---------------------------+            
            | Parallel<notes,quiz>Input |            
            +---------------------------+            
                 **               **                 
              ***                   ***              
            **                         **            
+----------------+                +----------------+ 
| PromptTemplate |                | PromptTemplate | 
+----------------+                +----------------+ 
          *                               *          
          *                               *          
          *                               *          
  +------------+                    +------------+   
  | ChatOpenAI |                    | ChatOpenAI |   
  +------------+                    +------------+   
          *                               *          
          *                               *          
          *                               *          
+-----------------+              +-----------------+ 
| StrOutputParser |              | StrOutputParser | 
+-----------------+              +-----------------+ 
                 **               **                 
                   ***         ***                   
                      **     **                      
           +----------------------------+            
           | Parallel<notes,quiz>Output |            
           +----------------------------+            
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
