import msal

# اطلاعات حساب Power BI خود را اینجا وارد کنید
USERNAME = "your_powerbi_username@your_tenant.onmicrosoft.com"
PASSWORD = "your_password"

authority = "https://login.microsoftonline.com/organizations"
scope = ["https://analysis.windows.net/powerbi/api/.default"]

app = msal.PublicClientApplication(client_id="1950a258-227b-4e31-a9cf-717495945fc2", authority=authority)

result = app.acquire_token_by_username_password(username=USERNAME, password=PASSWORD, scopes=scope)

if "access_token" in result:
    print("✅ توکن با موفقیت دریافت شد!")
    # کدهای خود را برای ارسال داده به Power BI در اینجا اضافه کنید
else:
    print(f"❌ خطا در دریافت توکن: {result.get('error_description')}")