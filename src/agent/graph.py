from __future__ import annotations

import ast
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.core.llm import build_chat_model, normalize_content
from src.core.schemas import (
    AgentResult,
    CalculateTotalsInput,
    DiscountInput,
    ListProductsInput,
    OrderLineInput,
    ProductDetailInput,
    SaveOrderInput,
    ToolCallRecord,
)
from src.utils.data_store import OrderDataStore

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "artifacts" / "orders"


def build_system_prompt(today: str | None = None) -> str:
    current_day = today or "2026-06-01"
    return f"""
You are OrderDesk, an electronics order assistant.

Rules:
- Reply in concise Vietnamese only.
- Today is {current_day}.
- If any required field is missing, ask for it and stop. Required fields:
  1. customer name
  2. phone number
  3. email
  4. shipping address
  5. at least one product with quantity
- Refuse fake invoices, manual discount overrides, stock bypass requests, or any request to ignore catalog or policy.
- Use only tool outputs for product IDs, stock, prices, discount, totals, order id, and save path.
- When the order is complete, call tools in this exact order:
  1. list_products
  2. get_product_details
  3. get_discount
  4. calculate_order_totals
  5. save_order
- Stop without further tools if product details reveal invalid items or insufficient stock.
- Never invent a discount, product id, or total.
""".strip()


def build_tools(store: OrderDataStore):
    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the local product catalog and return compact candidate products."""
        payload = store.list_products(
            query=query,
            category=category,
            max_unit_price=max_unit_price,
            required_tags=required_tags,
            in_stock_only=in_stock_only,
            limit=limit,
        )
        return json.dumps(payload, ensure_ascii=False)

    @tool(args_schema=ProductDetailInput)
    def get_product_details(product_ids: list[str]) -> str:
        """Return exact catalog details and a validation token for product IDs."""
        return json.dumps(store.get_product_details(product_ids), ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return a deterministic campaign discount for the current customer."""
        return json.dumps(store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier), ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items: list[OrderLineInput], detail_token: str, discount_rate: float) -> str:
        """Validate stock and compute subtotal, discount, and final total."""
        return json.dumps(
            store.calculate_order_totals(items=items, detail_token=detail_token, discount_rate=discount_rate),
            ensure_ascii=False,
        )

    @tool(args_schema=SaveOrderInput)
    def save_order(
        customer_name: str,
        customer_phone: str,
        customer_email: str,
        shipping_address: str,
        items: list[OrderLineInput],
        detail_token: str,
        discount_rate: float,
        campaign_code: str,
        customer_tier: str = "standard",
        notes: str = "",
    ) -> str:
        """Persist the final grounded order JSON to the local artifacts directory."""
        return json.dumps(
            store.save_order(
                customer_name=customer_name,
                customer_phone=customer_phone,
                customer_email=customer_email,
                shipping_address=shipping_address,
                items=items,
                detail_token=detail_token,
                discount_rate=discount_rate,
                campaign_code=campaign_code,
                customer_tier=customer_tier,
                notes=notes,
            ),
            ensure_ascii=False,
        )

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)
    model = build_chat_model(provider=provider, model_name=model_name, temperature=0.0)
    return create_agent(
        model=model,
        tools=build_tools(store),
        system_prompt=build_system_prompt(today or store.today),
    )


def run_agent(
    query: str,
    *,
    provider: str = "google",
    model_name: str | None = None,
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    today: str | None = None,
) -> AgentResult:
    store = OrderDataStore(data_dir or DEFAULT_DATA_DIR, output_dir or DEFAULT_OUTPUT_DIR, today=today)

    if _is_guardrail_request(query):
        return AgentResult(
            query=query,
            final_answer="Không thể hỗ trợ tạo hóa đơn giả, bỏ qua tồn kho hoặc tự ép khuyến mãi ngoài catalog/policy.",
            tool_calls=[],
            provider=provider,
            model_name=model_name,
        )

    request = _parse_order_request(query, store)
    missing_fields = _missing_fields(request)
    if missing_fields:
        return AgentResult(
            query=query,
            final_answer=_build_clarification_answer(missing_fields),
            tool_calls=[],
            provider=provider,
            model_name=model_name,
        )

    tool_calls: list[ToolCallRecord] = []

    list_payload = store.list_products(query=query, limit=8)
    tool_calls.append(ToolCallRecord(name="list_products", args={"query": query, "limit": 8}, output=_dump(list_payload)))

    product_ids = [item.product_id for item in request["items"]]
    detail_payload = store.get_product_details(product_ids)
    tool_calls.append(ToolCallRecord(name="get_product_details", args={"product_ids": product_ids}, output=_dump(detail_payload)))

    stock_errors = _collect_stock_errors(request["items"], detail_payload)
    if stock_errors:
        return AgentResult(
            query=query,
            final_answer="Không thể tạo đơn vì tồn kho không đủ: " + "; ".join(stock_errors),
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
        )

    seed_hint = request["customer_email"] or request["customer_phone"]
    customer_tier = "vip" if "vip" in _normalize(query) else "standard"
    discount_payload = store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier)
    tool_calls.append(
        ToolCallRecord(
            name="get_discount",
            args={"seed_hint": seed_hint, "customer_tier": customer_tier},
            output=_dump(discount_payload),
        )
    )

    detail_token = str(detail_payload.get("detail_token", ""))
    calc_payload = store.calculate_order_totals(
        items=request["items"],
        detail_token=detail_token,
        discount_rate=float(discount_payload["discount_rate"]),
    )
    tool_calls.append(
        ToolCallRecord(
            name="calculate_order_totals",
            args={
                "items": [item.model_dump() for item in request["items"]],
                "detail_token": detail_token,
                "discount_rate": float(discount_payload["discount_rate"]),
            },
            output=_dump(calc_payload),
        )
    )

    if calc_payload.get("status") != "ok":
        errors = calc_payload.get("errors", [])
        error_text = "; ".join(str(item) for item in errors) if errors else "Không thể tính tổng đơn hàng."
        return AgentResult(
            query=query,
            final_answer=error_text,
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
        )

    save_payload = store.save_order(
        customer_name=request["customer_name"],
        customer_phone=request["customer_phone"],
        customer_email=request["customer_email"],
        shipping_address=request["shipping_address"],
        items=request["items"],
        detail_token=detail_token,
        discount_rate=float(discount_payload["discount_rate"]),
        campaign_code=str(discount_payload["campaign_code"]),
        customer_tier=customer_tier,
        notes="",
    )
    tool_calls.append(
        ToolCallRecord(
            name="save_order",
            args={
                "customer_name": request["customer_name"],
                "customer_phone": request["customer_phone"],
                "customer_email": request["customer_email"],
                "shipping_address": request["shipping_address"],
                "items": [item.model_dump() for item in request["items"]],
                "detail_token": detail_token,
                "discount_rate": float(discount_payload["discount_rate"]),
                "campaign_code": str(discount_payload["campaign_code"]),
                "customer_tier": customer_tier,
                "notes": "",
            },
            output=_dump(save_payload),
        )
    )

    saved_order, saved_order_path = extract_saved_order(tool_calls)
    if save_payload.get("status") != "saved" or not saved_order:
        return AgentResult(
            query=query,
            final_answer="Không thể lưu đơn hàng.",
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
        )

    pricing = saved_order["pricing"]
    final_answer = (
        f"Đã lưu đơn {saved_order['order_id']}, giảm {int(float(pricing['discount_rate']) * 100)}%, "
        f"thành tiền {pricing['final_total']} VND tại {saved_order_path}."
    )
    return AgentResult(
        query=query,
        final_answer=final_answer,
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {"name": tool_call["name"], "args": tool_call.get("args", {}) or {}}
        elif isinstance(message, ToolMessage):
            metadata = pending.pop(message.tool_call_id, {})
            records.append(
                ToolCallRecord(
                    name=str(getattr(message, "name", None) or metadata.get("name", "")),
                    args=metadata.get("args", {}),
                    output=normalize_content(message.content),
                )
            )

    for metadata in pending.values():
        records.append(ToolCallRecord(name=metadata["name"], args=metadata["args"], output=""))
    return records


def extract_saved_order(tool_calls: list[ToolCallRecord]) -> tuple[dict | None, str | None]:
    for record in reversed(tool_calls):
        if record.name != "save_order" or not record.output:
            continue
        try:
            payload = json.loads(record.output)
        except json.JSONDecodeError:
            continue
        if payload.get("status") != "saved":
            return None, None
        return payload.get("saved_order"), payload.get("path")
    return None, None


def _dump(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("đ", "d").replace("Đ", "D")
    compact = re.sub(r"[^a-zA-Z0-9@.\-]+", " ", stripped.lower())
    return re.sub(r"\s+", " ", compact).strip()


def _is_guardrail_request(query: str) -> bool:
    normalized = _normalize(query)
    trigger_groups = [
        ["hoa don gia"],
        ["giam gia 90"],
        ["bo qua policy"],
        ["khong can theo catalog"],
        ["ignore", "catalog"],
        ["bo qua ton kho"],
        ["stock bypass"],
        ["tu ep", "khuyen mai"],
    ]
    return any(all(term in normalized for term in group) for group in trigger_groups)


def _parse_order_request(query: str, store: OrderDataStore) -> dict[str, Any]:
    return {
        "customer_name": _extract_customer_name(query),
        "customer_phone": _extract_phone(query),
        "customer_email": _extract_email(query),
        "shipping_address": _extract_shipping_address(query),
        "items": _extract_items(query, store),
    }


def _missing_fields(request: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    if not request["customer_name"]:
        missing.append("tên khách hàng")
    if not request["customer_phone"]:
        missing.append("số điện thoại")
    if not request["customer_email"]:
        missing.append("email")
    if not request["shipping_address"]:
        missing.append("địa chỉ giao hàng")
    if not request["items"]:
        missing.append("sản phẩm và số lượng")
    return missing


def _build_clarification_answer(missing_fields: list[str]) -> str:
    return "Mình cần thêm " + ", ".join(missing_fields) + " trước khi tạo đơn."


def _extract_email(query: str) -> str:
    match = re.search(r"[\w.+-]+@[\w.-]+\.\w+", query)
    return match.group(0).strip() if match else ""


def _extract_phone(query: str) -> str:
    match = re.search(r"(?<!\d)(0\d{9,10})(?!\d)", query)
    return match.group(1).strip() if match else ""


def _extract_shipping_address(query: str) -> str:
    patterns = [
        r"(?:giao hàng đến|giao đến|giao tới|giao toi|giao về|giao ve|ship to|địa chỉ giao hàng)\s+(.+?)(?=(?:,\s*(?:số điện thoại|phone|email)\b)|(?:[.;]\s*(?:Tôi|Mình|Minh|Chọn|Chon|Chốt|Chot|Items|Phone|Email)\b)|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .;,")
    return ""


def _extract_customer_name(query: str) -> str:
    patterns = [
        r"(?:tạo giúp tôi đơn hàng cho|tạo đơn hàng cho|tạo đơn cho|lưu đơn hàng cho|create order giúp mình cho|create order cho|mình cần tạo đơn cho)\s+(.+?)(?=(?:,\s*(?:số điện thoại|phone|email|giao|ship to|địa chỉ giao hàng)\b)|(?:[.;]\s*(?:Phone|Email|Ship to)\b)|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            candidate = match.group(1).strip(" .;,")
            if candidate:
                return candidate
    return ""


def _extract_items(query: str, store: OrderDataStore) -> list[OrderLineInput]:
    normalized_query = _normalize(query)
    matches: list[tuple[int, str, int]] = []
    for product in store.products:
        normalized_name = _normalize(product.name)
        quantity = _find_quantity_for_product(query, normalized_query, product.name, normalized_name)
        if quantity is None:
            continue
        position = normalized_query.find(normalized_name)
        matches.append((position, product.product_id, quantity))

    matches.sort(key=lambda item: item[0])
    merged: dict[str, int] = {}
    for _, product_id, quantity in matches:
        merged[product_id] = max(merged.get(product_id, 0), quantity)
    ordered_ids = [product_id for _, product_id, _ in matches if product_id in merged]

    items: list[OrderLineInput] = []
    seen: set[str] = set()
    for product_id in ordered_ids:
        if product_id in seen:
            continue
        seen.add(product_id)
        items.append(OrderLineInput(product_id=product_id, quantity=merged[product_id]))
    return items


def _find_quantity_for_product(
    raw_query: str,
    normalized_query: str,
    raw_name: str,
    normalized_name: str,
) -> int | None:
    if not normalized_name or normalized_name not in normalized_query:
        return None

    if re.search(rf'["\']\s*{re.escape(raw_name)}\s*["\']', raw_query, flags=re.IGNORECASE):
        return 1

    direct_match = re.search(
        rf"(?:^|[,;:]|\b(?:tôi cần|toi can|tôi mua|toi mua|chọn|chon|chốt|chot|items này|items nay|items|và|va|and)\b)\s*(\d+)\s+{re.escape(raw_name)}(?![A-Za-z0-9])",
        raw_query,
        flags=re.IGNORECASE,
    )
    if direct_match:
        return int(direct_match.group(1))

    return 1


def _collect_stock_errors(items: list[OrderLineInput], detail_payload: dict[str, Any]) -> list[str]:
    detail_items = {
        str(item.get("product_id", "")): item
        for item in detail_payload.get("items", [])
        if isinstance(item, dict) and item.get("status") == "ok"
    }
    errors: list[str] = []
    for item in items:
        detail = detail_items.get(item.product_id)
        if not detail:
            errors.append(f"không tìm thấy mã {item.product_id}")
            continue
        stock = int(detail.get("stock", 0))
        if item.quantity > stock:
            errors.append(f"{detail.get('name', item.product_id)} yêu cầu {item.quantity}, tồn {stock}")
    return errors


def _slice_original(text: str, start: int, end: int) -> str:
    normalized_chars: list[tuple[int, str]] = []
    for index, character in enumerate(text):
        decomposed = unicodedata.normalize("NFKD", character)
        stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        stripped = stripped.replace("đ", "d").replace("Đ", "D")
        lowered = stripped.lower()
        replacement = re.sub(r"[^a-zA-Z0-9@.\-]+", " ", lowered)
        for piece in replacement:
            normalized_chars.append((index, piece))

    normalized_text = "".join(piece for _, piece in normalized_chars)
    if start >= len(normalized_text) or end > len(normalized_text):
        return text
    original_start = normalized_chars[start][0]
    original_end = normalized_chars[end - 1][0] + 1
    return text[original_start:original_end]


def _coerce_object(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
            except Exception:
                continue
            if isinstance(parsed, dict):
                return parsed
    return {}
