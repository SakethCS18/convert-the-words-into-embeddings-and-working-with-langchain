from sentence_transformers import SentenceTransformer,util

model=SentenceTransformer("all-MiniLM-L6-v2")
texts=["I love dogs", "Puppies are adorable",
         "Python is a programming language", "I write code in Java"]
emb=model.encode(texts)
print(emb.shape)
print(model.similarity(emb,emb))

print('-'*22)

# print("see it in 2d")

# import matplotlib.pyplot as plt
# from sklearn.decomposition import PCA

# xy=PCA(n_components=2).fit_transform(emb)

# UMAP (use with 15+ sentences):
# import umap
# xy = umap.UMAP(n_neighbors=5, random_state=42).fit_transform(emb)

# plt.scatter(xy[:, 0], xy[:, 1])
# for (x, y), t in zip(xy, texts):
#     plt.annotate(t, (x, y))
# plt.show()

docs = [
 "The cat sleeps on the sofa", "Dogs love to play fetch",
 "Elephants have great memory", "Parrots can mimic speech",
 "Hyderabad is famous for biryani", "I cooked pasta for dinner",
 "Mangoes are sweet in summer", "Green tea is refreshing",
 "Python is great for AI", "Our server crashed last night",
 "Use Git to track code changes", "The API returned a 404 error",
 "India won the cricket match", "She runs five km every morning",
 "The football final went to penalties", "Chess improves concentration",
 "The train to Delhi is late", "Book your flight tickets early",
 "Goa has beautiful beaches", "Heavy rain flooded the roads","dog is playing with the ball",
 "cat is drinking milk"]


emb2=model.encode(docs,normalize_embeddings=True)
def search(query,k=3):
    q=model.encode(query,normalize_embeddings=True)
    # print("just to understand","*"*22)
    # print("user query encode into : ")
    # print(q)
    
    # print("printing all answers returned ")
    # print(util.semantic_search(q,emb2, top_k=k)) 
    
    
    print("In loop")
    for hit in util.semantic_search(q,emb2,top_k=k)[0]:
        print(f"{hit['score']:.3f}  {docs[hit['corpus_id']]}")

while (query := input("\nSearch (q to quit): ")) != "q":
    search(query)

# working with langchain

from dotenv import load_dotenv
from langchain_groq import ChatGroq
load_dotenv()

llm=ChatGroq(model="openai/gpt-oss-20b",temperature=1.8)
user_query=input("enter the question: ")
res=llm.invoke(user_query)
print("response is: ")
print(res.content)

# to know the tools and the tokens details and other data of the model

print("original response")
print(res)

from langchain_core.messages import (BaseMessage, SystemMessage, HumanMessage, AIMessage)
history: list[BaseMessage]=[SystemMessage(content="You are a friendly teacher"),
HumanMessage(content="My name is Saketh.")]

reply=llm.invoke(history)
print(reply.content)
print(reply.usage_metadata)

history.append(reply)
# print("after append history :")
# print(history)
# print("*"*15)
history.append(HumanMessage(content="What is my name?"))
print(llm.invoke(history).content)

for m in history:
    print(m.type, "->", isinstance(m, BaseMessage))

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt=ChatPromptTemplate.from_messages([
    ("system","You are a friendly teacher"),
    ("human", "Explain {topic} to a {level} student.")])

chain = prompt | llm | StrOutputParser()

for chunk in chain.stream({"topic": "cosine similarity", "level": "beginner"}):
    print(chunk, end="", flush=True)

def ask(question):
    q = model.encode(question, normalize_embeddings=True)
    hits = util.semantic_search(q, emb2, top_k=3)[0]
    context = "\n".join(docs[h["corpus_id"]] for h in hits)
    return llm.invoke(
        f"Answer only from this context:\n{context}\n\nQuestion: {question}").content

print(ask("What went wrong with our tech?"))








