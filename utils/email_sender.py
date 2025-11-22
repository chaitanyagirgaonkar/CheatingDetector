import smtplib
from email.message import EmailMessage

def send_email_with_attachment(to_email, subject, body, attachment_path):
    EMAIL_SENDER = "addemail@gmail.com"
    EMAIL_PASSWORD = "add your gmail pass" 

    msg = EmailMessage()
    msg["From"] = EMAIL_SENDER
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    # Attach screenshot
    with open(attachment_path, "rb") as f:
        file_data = f.read()
        file_name = attachment_path.split("/")[-1]

    msg.add_attachment(file_data, maintype="image", subtype="jpeg", filename=file_name)

    # Send email
    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(EMAIL_SENDER, EMAIL_PASSWORD)
        smtp.send_message(msg)

    print("\n[✔] Email sent successfully with screenshot!\n")
