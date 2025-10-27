from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import google.generativeai as genai
from langchain_core.prompts import PromptTemplate
from transformers import pipeline
from huggingface_hub import InferenceClient
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
import torch
import json
import os
from huggingface_hub import login


def extract_text_page(file_path):
    words = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            if line != '/n':
                words.append(line)
    return words


def create_vector_database(database, embeddings):
    vector_store = FAISS.from_texts(database, embeddings)
    vector_store.save_local("faiss_index")

def create_retriver(database, embeddings, nums_k = 4):
    vectorstore = FAISS.load_local(
        "D:/VNMENTORS/RAG_Api/api/faiss_index",
        embeddings,
        allow_dangerous_deserialization=True 
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": nums_k})
    return retriever

def generate_for_request(message):
    respones = retriever.invoke(f'what is {message} mean?')
    content = ""
    for doc in respones:
        content += doc.page_content

    prompt = f"""
    Context:
    {content}

    Question:
    Give the English meanings of the word "{message}" and write a short paragraph really using it and its relatives. Follow the context and response as a document.
    """
    answer = model.generate_content(prompt).text
    return answer

genai.configure(api_key=os.getenv('GG_API_KEY'))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
dic = extract_text_page('D:/VNMENTORS/RAG_Api/api/rag_data/dictionarys/Oxford-Word-List-With-Definition.txt')
retriever = create_retriver(dic, embeddings)
model = genai.GenerativeModel("gemini-2.5-pro")

class MyCustomAPIView(APIView):
    def get(self, request, message , format=None):
        answer = generate_for_request(message)
        return Response({"message": answer}, status=status.HTTP_200_OK)

    def post(self, request, format=None):
        # Custom logic for POST requests
        data = request.data
        return Response({"received_data": data}, status=status.HTTP_201_CREATED)