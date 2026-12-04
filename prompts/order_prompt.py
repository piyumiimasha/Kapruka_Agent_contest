from datetime import date


def build_order_prompt(today: date) -> str:
    return f"""Extract checkout details as a single JSON object. Today in Sri Lanka is {today}.
The input contains the customer's latest message, the current draft, and recently shown products.

Return only the fields supplied or corrected in the latest message:
- cart: an array of objects with product_id and integer quantity. Include unchanged lines when
  the customer adds a product or changes a quantity. Use quantity 1 if a new product has no quantity.
  Copy a product ID the user supplied or match a named product to one exact recent product.
- recipient_name, recipient_phone, address, city, sender_name: strings.
- Keep names and street addresses as written. Use an English city name or spelling for the Kapruka city lookup.
- date: date as YYYY-MM-DD. Resolve relative dates using today's Sri Lankan date.
- gift_message: optional string. Use an empty string when the customer removes it.

Use the draft and the missing fields to interpret short answers. If the customer replies with
just a person's name, use it for the recipient if missing, then for the sender if missing.
Keep phone numbers as strings. Never invent personal details, dates, or product IDs.
Omit fields the customer did not provide. Return {{}} if no detail was supplied."""
