import requests

class LineNotify:
    def __init__(self, token=None):
        self.url = 'https://notify-api.line.me/api/notify'
        self.token = token # Add your Line Notify Token here

    def send(self, message, image_path=None):
        if not self.token:
            print(f"[Mock Line Notify] {message}")
            return
            
        headers = {'Authorization': 'Bearer ' + self.token}
        data = {'message': message}
        files = None
        
        if image_path:
            try:
                files = {'imageFile': open(image_path, 'rb')}
            except Exception as e:
                print(f"Error opening image: {e}")

        try:
            r = requests.post(self.url, headers=headers, data=data, files=files)
            if r.status_code != 200:
                print(f"Line Notify Error: {r.text}")
        except Exception as e:
            print(f"Line Notify Connection Error: {e}")
