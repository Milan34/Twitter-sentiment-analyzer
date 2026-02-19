import secrets
secret_key = secrets.token_hex(16)  # Generates a random 32-character hex string
print("Your secret key:", secret_key)
