import sys
sys.path.append('.')

print("Testing utils import...")

try:
    import utils
    print("utils module imported successfully")
    print("Available functions:", [x for x in dir(utils) if not x.startswith('_')])
except Exception as e:
    print("Error importing utils:", e)

try:
    from utils import predict_premium
    print("predict_premium imported successfully")
except Exception as e:
    print("Error importing predict_premium:", e)

# Try to read the file directly
print("\nReading utils.py content:")
with open('utils.py', 'r') as f:
    content = f.read()
    print(content)