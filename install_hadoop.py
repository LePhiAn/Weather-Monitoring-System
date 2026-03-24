import os
import urllib.request
import winreg

def add_to_user_path(new_path):
    try:
        # Open the registry key for the current user's environment variables
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_ALL_ACCESS)
        
        # Get current PATH
        try:
            current_path, _ = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            current_path = ""
            
        # Add new_path if not already there
        if new_path not in current_path:
            updated_path = current_path + ";" + new_path if current_path else new_path
            winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, updated_path)
            print("Đã thêm", new_path, "vào biến PATH.")
        else:
            print(new_path, "đã có sẵn trong biến PATH.")
            
        winreg.CloseKey(key)
    except Exception as e:
        print("Lỗi khi cập nhật PATH:", e)

def set_user_env_var(name, value):
    try:
        key = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_ALL_ACCESS)
        winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
        winreg.CloseKey(key)
        print(f"Đã set biến {name}={value}")
    except Exception as e:
        print(f"Lỗi khi cập nhật biến {name}:", e)

def main():
    hadoop_dir = r"C:\hadoop\bin"
    print(f"1. Tạo thư mục {hadoop_dir}...")
    os.makedirs(hadoop_dir, exist_ok=True)
    
    winutils_url = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.2.2/bin/winutils.exe"
    hadoop_dll_url = "https://raw.githubusercontent.com/cdarlint/winutils/master/hadoop-3.2.2/bin/hadoop.dll"
    
    print("2. Đang tải winutils.exe (Có thể mất vài giây)...")
    urllib.request.urlretrieve(winutils_url, os.path.join(hadoop_dir, "winutils.exe"))
    
    print("3. Đang tải hadoop.dll...")
    urllib.request.urlretrieve(hadoop_dll_url, os.path.join(hadoop_dir, "hadoop.dll"))
    
    print("4. Cài đặt biến môi trường...")
    set_user_env_var("HADOOP_HOME", r"C:\hadoop")
    add_to_user_path(r"C:\hadoop\bin")
    
    print("\n✅ HOÀN TẤT CÀI ĐẶT!")
    print("\n⚠️ VUI LÒNG TẮT VS CODE (HOẶC TẮT TERMINAL HIỆN TẠI) VÀ BẬT LẠI ĐỂ WINDOWS NHẬN BIẾN MÔI TRƯỜNG MỚI.")

if __name__ == "__main__":
    main()
