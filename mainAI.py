import google.generativeai as genai
import os
import pypdf as pdf
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import jaccard_score
import numpy as np
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GENAI_API_KEY")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-1.5-flash")

nlp = spacy.load("en_core_web_sm")

def extract(file_path):
    doc = pdf.PdfReader(file_path)
    text = ""
    for page in doc.pages:  # Fixed indentation here
        text += page.extract_text() + "\n"
    return text

x = extract(input("ENTER YOUR RESUME FILE PATH HERE: "))
x = x.lower()
y = str(input("ENTER YOUR JOB DESCRIPTION HERE: "))

doc = nlp(y)

structured_data = {
    "PERSON": [],
    "ORG": [],
    "DATE": [],
    "SKILLS": [],
    "EDUCATION": [],
    "JOB_TITLE": []
}

for ent in doc.ents:
    if ent.label_ == "PERSON":
        structured_data["PERSON"].append(ent.text)
    elif ent.label_ == "ORG":
        structured_data["ORG"].append(ent.text)
    elif ent.label_ == "DATE":
        structured_data["DATE"].append(ent.text)
    elif ent.label_ == "SKILLS":
        structured_data["SKILLS"].append(ent.text)
    elif ent.label_ == "EDUCATION":
        structured_data["EDUCATION"].append(ent.text)
    elif ent.label_ == "JOB_TITLE":
        structured_data["JOB_TITLE"].append(ent.text)

skills_list = [
    "python", "java", "c++", "c#", "javascript", "typescript", "go", "ruby", "php",
    "sql", "mysql", "postgresql", "mongodb", "oracle", "data analysis", "data visualization",
    "machine learning", "deep learning", "artificial intelligence", "nlp", "computer vision",
    "cloud computing", "aws", "azure", "gcp", "docker", "kubernetes", "devops",
    "linux", "unix", "bash", "powershell", "git", "github", "gitlab", "jira",
    "agile", "scrum", "tensorflow", "pytorch", "scikit-learn", "keras", "pandas", "numpy",
    "matplotlib", "seaborn", "power bi", "tableau", "excel", "vba", "etl", "spark", "hadoop",
    "rest api", "graphql", "react", "angular", "vue", "node.js", "express", "django", "flask",
    "spring boot", "microservices", "api development", "oop", "object-oriented programming",
    "test-driven development", "unit testing", "selenium", "cypress", "pytest", "performance tuning",
    "networking", "cybersecurity", "penetration testing", "blockchain", "smart contracts",
    "sql server", "data engineering", "big data", "data modeling", "data pipeline", "etl pipeline",
    "business analysis", "project management", "problem solving", "communication", "teamwork",
    "leadership", "time management", "critical thinking", "presentation skills", "documentation"
]

job_titles_list = [
    "software engineer", "developer", "programmer", "full stack developer", "front end developer",
    "back end developer", "data scientist", "data analyst", "data engineer", "machine learning engineer",
    "ai engineer", "nlp engineer", "business analyst", "project manager", "devops engineer",
    "cloud engineer", "system administrator", "network engineer", "security analyst",
    "penetration tester", "qa engineer", "test engineer", "mobile developer", "ios developer",
    "android developer", "web developer", "software architect", "solutions architect",
    "database administrator", "etl developer", "big data engineer", "blockchain developer",
    "cybersecurity engineer", "it consultant", "technical lead", "team lead", "product manager"
]


for token in doc:
    word = token.text.lower()
    if word in skills_list:
        structured_data["SKILLS"].append(token.text)

    token_phrase = " ".join([w.text.lower() for w in token.subtree])
    if token_phrase in job_titles_list:
        structured_data["JOB_TITLE"].append(token.text)


vectorizer = TfidfVectorizer() 
tfidf_matrix = vectorizer.fit_transform([x, y])
similarity_score = cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0]
s_score = similarity_score * 100
tfidf_bin = (tfidf_matrix > 0).astype(int)
jj_score = jaccard_score(tfidf_bin[0].toarray()[0], tfidf_bin[1].toarray()[0])
j_score = jj_score * 100


matched_skills = [skill for skill in skills_list if skill.lower() in x.lower()]

prompt = f"I want you to run a indepth analysis of my resume and the job description I am applying for. Here is my resume: {x} Here is the job description: {y} Please provide me with a detailed comparison of my resume and the job description, highlighting the key skills and experiences that match, as well as any gaps or areas for improvement. Additionally, please suggest specific ways I can tailor my resume to better align with the job requirements and increase my chances of being selected for an interview. Also give final percetage of how similar my resume is to the job description. Also take in the cosine similtary of the two texts which is {s_score}% and factor that into your analysis. Also factor in the word similatries from the following matched skills: {matched_skills} and factor that into your analysis. take into the acccount the jaccard score now aswell from the two texts which is {j_score}% and factor that into your analysis. "

response = model.generate_content(prompt)

print("=== Gemini Output ===")
print(response.text)