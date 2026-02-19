import zipfile
import os

# File paths
zip_path = "C:/Users/USER/PyCharmProjects/TWITTER SENTIMENT ANALYZER/datasets/sentiment140.zip"
extract_path = "C:/Users/USER/PyCharmProjects/TWITTER SENTIMENT ANALYZER/datasets"

# Function to extract the dataset
def extract_dataset():
    if not os.path.exists(os.path.join(extract_path, 'training.1600000.processed.noemoticon.csv')):
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
        print("Dataset extracted successfully.")
    else:
        print("Dataset already extracted.")

if __name__ == "__main__":
    extract_dataset()


