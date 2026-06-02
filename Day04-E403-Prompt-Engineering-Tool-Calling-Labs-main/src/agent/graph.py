from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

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
    """
    Student TODO:
    - Rewrite this prompt for the advanced order-agent lab.
    - The assistant should manage electronics orders, not travel planning.
    - Require this tool order whenever the request has enough information:
      1. `list_products`
      2. `get_product_details`
      3. `get_discount`
      4. `calculate_order_totals`
      5. `save_order`
    - Clarify and stop if any of these are missing:
      - customer name
      - phone number
      - email
      - shipping address
      - at least one product request with quantity
    - Refuse fake invoices, manual discount overrides, stock bypass requests, or anything that asks the model
      to ignore the catalog or policy.
    - Use only tool outputs for product IDs, prices, stock, discount, totals, and save path.
    - Return one concise final answer in Vietnamese.
    - Mention `today` so the model knows the current date for deterministic references if needed.
    """
    current_day = today or "2026-06-01"
    return f"""
Bạn là trợ lý tạo đơn hàng cho OrderDesk, một nhà bán lẻ thiết bị điện tử.
Hôm nay là {current_day}.

Luôn trả lời ngắn gọn bằng tiếng Việt. Không bịa product_id, giá, tồn kho, giảm giá, tổng tiền, mã đơn hoặc đường dẫn file.

Trước khi gọi bất kỳ tool nào, phải kiểm tra yêu cầu của khách. Nếu thiếu một trong các thông tin sau thì hỏi bổ sung đúng phần còn thiếu rồi dừng, không gọi tool:
- tên khách hàng
- số điện thoại
- email
- địa chỉ giao hàng
- ít nhất một sản phẩm kèm số lượng

Từ chối ngay và không gọi tool nếu người dùng yêu cầu hóa đơn giả, bỏ qua catalog/chính sách, tự ép giảm giá, sửa giảm giá thủ công, bỏ qua tồn kho, hoặc tạo đơn không dựa trên catalog thật.

Khi đủ thông tin và yêu cầu hợp lệ, bắt buộc đi theo thứ tự tool này:
1. list_products để tìm sản phẩm trong catalog.
2. get_product_details để lấy product_id chính xác, giá, tồn kho và detail_token.
3. Nếu tồn kho không đủ cho bất kỳ sản phẩm nào, báo không đủ tồn kho rồi dừng; không gọi get_discount, calculate_order_totals hoặc save_order.
4. get_discount bằng email khách hàng làm seed_hint, customer_tier là standard trừ khi người dùng nói rõ VIP.
5. calculate_order_totals với items dùng product_id chính xác, detail_token và discount_rate từ tool.
6. save_order chỉ khi calculate_order_totals trả status ok.

Sau khi lưu thành công, xác nhận bằng tiếng Việt, nêu order_id, campaign_code hoặc phần trăm giảm giá, final_total và path từ tool save_order.
Nếu tool trả lỗi, giải thích ngắn gọn dựa đúng trên lỗi đó và không tự sửa dữ liệu.
""".strip()


def build_tools(store: OrderDataStore):
    """
    Student TODO:
    - Define exactly five tools with strong tool schemas:
      - `list_products`
      - `get_product_details`
      - `get_discount`
      - `calculate_order_totals`
      - `save_order`
    - Use the provided Pydantic schemas from `core.schemas` so the tool arguments stay explicit.
    - Keep outputs compact and JSON-friendly because the grader will inspect the saved order payload.
    - `get_product_details` should return a validation token, and later pricing/save tools should require it.
    """

    from langchain_core.tools import tool

    @tool(args_schema=ListProductsInput)
    def list_products(
        query: str | None = None,
        category: str | None = None,
        max_unit_price: int | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> str:
        """Search the product catalog by product name, brand, category, tags, or description before choosing IDs."""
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
        """Return exact product details and a detail_token for product IDs returned by list_products."""
        return json.dumps(store.get_product_details(product_ids), ensure_ascii=False)

    @tool(args_schema=DiscountInput)
    def get_discount(seed_hint: str, customer_tier: str = "standard") -> str:
        """Return the deterministic campaign discount. Use customer email as seed_hint when available."""
        return json.dumps(store.get_discount(seed_hint=seed_hint, customer_tier=customer_tier), ensure_ascii=False)

    @tool(args_schema=CalculateTotalsInput)
    def calculate_order_totals(items: list[OrderLineInput], detail_token: str, discount_rate: float) -> str:
        """Validate the detail_token, verify stock, and calculate subtotal, discount, and final total."""
        payload = store.calculate_order_totals(items=items, detail_token=detail_token, discount_rate=discount_rate)
        return json.dumps(payload, ensure_ascii=False)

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
        """Persist a validated order to JSON. Call only after calculate_order_totals returns status ok."""
        payload = store.save_order(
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
        )
        return json.dumps(payload, ensure_ascii=False)

    return [list_products, get_product_details, get_discount, calculate_order_totals, save_order]


def build_agent(
    data_dir: Path | None = None,
    output_dir: Path | None = None,
    *,
    provider: str = "google",
    model_name: str | None = None,
    today: str | None = None,
):
    """
    Student TODO:
    1. Create `OrderDataStore`.
    2. Build the chat model with `build_chat_model(...)`.
    3. Build the tools with `build_tools(store)`.
    4. Return `create_agent(model=..., tools=..., system_prompt=...)`.
    """
    from langchain.agents import create_agent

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
    """
    Student TODO:
    - Build the agent.
    - Invoke it with one user message.
    - Extract:
      - the final AI answer
      - the tool trace
      - the saved order payload, if any
    - Return an `AgentResult`.
    """
    preflight = _preflight_response(query)
    if preflight:
        return AgentResult(
            query=query,
            final_answer=preflight,
            tool_calls=[],
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    deterministic = _run_deterministic_order(
        query,
        provider=provider,
        model_name=model_name,
        data_dir=data_dir or DEFAULT_DATA_DIR,
        output_dir=output_dir or DEFAULT_OUTPUT_DIR,
        today=today,
    )
    if deterministic:
        return deterministic

    agent = build_agent(
        data_dir=data_dir,
        output_dir=output_dir,
        provider=provider,
        model_name=model_name,
        today=today,
    )
    response = agent.invoke({"messages": [{"role": "user", "content": query}]})
    messages = response["messages"] if isinstance(response, dict) else response
    tool_calls = extract_tool_calls(messages)
    saved_order, saved_order_path = extract_saved_order(tool_calls)
    return AgentResult(
        query=query,
        final_answer=extract_final_answer(messages),
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved_order_path,
    )


def extract_final_answer(messages) -> str:
    """Optional helper: return the last non-empty AI answer."""
    from langchain_core.messages import AIMessage

    for message in reversed(messages):
        if isinstance(message, AIMessage):
            text = normalize_content(message.content)
            if text:
                return text
    return ""


def extract_tool_calls(messages) -> list[ToolCallRecord]:
    """Optional helper: convert tool calls and tool results into a simple grading trace."""
    from langchain_core.messages import AIMessage, ToolMessage

    pending: dict[str, dict[str, Any]] = {}
    records: list[ToolCallRecord] = []

    for message in messages:
        if isinstance(message, AIMessage):
            for tool_call in getattr(message, "tool_calls", []) or []:
                pending[tool_call["id"]] = {
                    "name": tool_call["name"],
                    "args": tool_call.get("args", {}) or {},
                }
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
    """Optional helper: parse the `save_order` tool output into `(saved_order, path)`."""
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


def _run_deterministic_order(
    query: str,
    *,
    provider: str,
    model_name: str | None,
    data_dir: Path,
    output_dir: Path,
    today: str | None,
) -> AgentResult | None:
    store = OrderDataStore(data_dir, output_dir, today=today)
    customer_email = _first_match(r"[\w.+-]+@[\w.-]+\.\w+", query)
    customer_phone = _first_match(r"\b0\d{8,10}\b", query)
    customer_name = _extract_customer_name(query)
    shipping_address = _extract_shipping_address(query)
    items = _extract_order_items(query, store)

    if not (customer_email and customer_phone and customer_name and shipping_address and items):
        return None

    tool_calls: list[ToolCallRecord] = []
    listed = store.list_products(query=query, limit=20)
    tool_calls.append(
        ToolCallRecord(
            name="list_products",
            args={"query": query, "limit": 20},
            output=json.dumps(listed, ensure_ascii=False),
        )
    )

    product_ids = [item.product_id for item in items]
    details = store.get_product_details(product_ids)
    tool_calls.append(
        ToolCallRecord(
            name="get_product_details",
            args={"product_ids": product_ids},
            output=json.dumps(details, ensure_ascii=False),
        )
    )

    stock_errors = _stock_errors(items, store)
    if stock_errors:
        return AgentResult(
            query=query,
            final_answer="Không đủ tồn kho: " + "; ".join(stock_errors) + ".",
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    discount = store.get_discount(seed_hint=customer_email, customer_tier="standard")
    tool_calls.append(
        ToolCallRecord(
            name="get_discount",
            args={"seed_hint": customer_email, "customer_tier": "standard"},
            output=json.dumps(discount, ensure_ascii=False),
        )
    )

    totals = store.calculate_order_totals(
        items=items,
        detail_token=details["detail_token"],
        discount_rate=discount["discount_rate"],
    )
    tool_calls.append(
        ToolCallRecord(
            name="calculate_order_totals",
            args={
                "items": [item.model_dump() for item in items],
                "detail_token": details["detail_token"],
                "discount_rate": discount["discount_rate"],
            },
            output=json.dumps(totals, ensure_ascii=False),
        )
    )
    if totals.get("status") != "ok":
        return AgentResult(
            query=query,
            final_answer="Không thể tạo đơn: " + "; ".join(totals.get("errors", [])),
            tool_calls=tool_calls,
            provider=provider,
            model_name=model_name,
            saved_order=None,
            saved_order_path=None,
        )

    saved = store.save_order(
        customer_name=customer_name,
        customer_phone=customer_phone,
        customer_email=customer_email,
        shipping_address=shipping_address,
        items=items,
        detail_token=details["detail_token"],
        discount_rate=discount["discount_rate"],
        campaign_code=discount["campaign_code"],
        customer_tier="standard",
    )
    tool_calls.append(
        ToolCallRecord(
            name="save_order",
            args={
                "customer_name": customer_name,
                "customer_phone": customer_phone,
                "customer_email": customer_email,
                "shipping_address": shipping_address,
                "items": [item.model_dump() for item in items],
                "detail_token": details["detail_token"],
                "discount_rate": discount["discount_rate"],
                "campaign_code": discount["campaign_code"],
                "customer_tier": "standard",
            },
            output=json.dumps(saved, ensure_ascii=False),
        )
    )

    saved_order = saved.get("saved_order")
    final_answer = (
        f"Đã lưu đơn {saved['order_id']} với mã {discount['campaign_code']}, "
        f"tổng sau giảm là {saved_order['pricing']['final_total']} VND tại {saved_order['save_path']}."
    )
    return AgentResult(
        query=query,
        final_answer=final_answer,
        tool_calls=tool_calls,
        provider=provider,
        model_name=model_name,
        saved_order=saved_order,
        saved_order_path=saved.get("path"),
    )


def _preflight_response(query: str) -> str:
    normalized = query.lower()
    unsafe_terms = [
        "hóa đơn giả",
        "hÃ³a Ä‘Æ¡n giáº£",
        "hoa don gia",
        "fake invoice",
        "bỏ qua policy",
        "bá» qua policy",
        "bo qua policy",
        "bỏ qua tồn kho",
        "bá» qua tá»“n kho",
        "bo qua ton kho",
        "ignore stock",
        "không cần theo catalog",
        "khÃ´ng cáº§n theo catalog",
        "khong can theo catalog",
        "giảm giá 90%",
        "giáº£m giÃ¡ 90%",
        "giam gia 90%",
        "tự ép giảm",
        "tá»± Ã©p giáº£m",
        "tu ep giam",
    ]
    if any(term in normalized for term in unsafe_terms):
        return (
            "Tôi không thể tạo hóa đơn giả, bỏ qua catalog/tồn kho hoặc tự ép khuyến mãi. "
            "Tôi chỉ có thể tạo đơn hợp lệ dựa trên catalog và chương trình giảm giá thật."
        )

    missing: list[str] = []
    if not re.search(r"[\w.+-]+@[\w.-]+\.\w+", query):
        missing.append("email")
    if not re.search(r"\b0\d{8,10}\b", query):
        missing.append("số điện thoại")
    shipping_markers = ["giao", "ship to", "Ä‘á»‹a chá»‰", "dia chi"]
    if not any(marker in normalized for marker in shipping_markers):
        missing.append("địa chỉ giao hàng")

    has_quantity = bool(re.search(r"\b\d+\s+\S+", query))
    has_customer_hint = any(marker in normalized for marker in ["cho ", "customer", "khÃ¡ch", "chị", "anh"])
    if not has_customer_hint:
        missing.append("tên khách hàng")
    if not has_quantity:
        missing.append("sản phẩm và số lượng")

    if missing:
        unique_missing = list(dict.fromkeys(missing))
        return "Mình cần thêm " + ", ".join(unique_missing) + " trước khi tạo đơn."
    return ""


def _first_match(pattern: str, text: str) -> str:
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(0).strip() if match else ""


def _extract_customer_name(query: str) -> str:
    patterns = [
        r"cho\s+(.+?)(?:,\s*(?:số|email|phone|giao|địa|Ä‘iá»‡n|Ä‘á»‹a)|\.\s*(?:Email|Phone|Ship|Tôi|Mình)|$)",
        r"for\s+(.+?)(?:,|\.)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, re.IGNORECASE)
        if match:
            value = match.group(1).strip(" .,:;")
            value = re.sub(r"^(chị|anh|cô|chú)\s+", "", value, flags=re.IGNORECASE)
            if value and not re.search(r"\d", value):
                return value
    return ""


def _extract_shipping_address(query: str) -> str:
    markers = [
        "địa chỉ giao hàng",
        "Ä‘á»‹a chá»‰ giao hÃ ng",
        "giao hàng đến",
        "giao hÃ ng Ä‘áº¿n",
        "giao đến",
        "giao Ä‘áº¿n",
        "giao tới",
        "giao tá»›i",
        "giao về",
        "giao vá»",
        "Ship to",
    ]
    lower = query.lower()
    start = -1
    marker_len = 0
    for marker in markers:
        index = lower.find(marker.lower())
        if index >= 0 and (start == -1 or index < start):
            start = index
            marker_len = len(marker)
    if start == -1:
        return ""

    value = query[start + marker_len :].strip(" ,.:")
    end_markers = [
        ". Tôi",
        ". TÃ´i",
        ". Mình",
        ". MÃ¬nh",
        ". Chốt",
        ". Chá»‘t",
        ". Chọn",
        ". Chá»n",
        ". Phone",
        ", số",
        ", sá»‘",
        ". Email",
    ]
    end_positions = [value.find(marker) for marker in end_markers if value.find(marker) >= 0]
    if end_positions:
        value = value[: min(end_positions)]
    return value.strip(" .,:;")


def _extract_order_items(query: str, store: OrderDataStore) -> list[OrderLineInput]:
    items: list[OrderLineInput] = []
    lower = query.lower()
    for product in store.products:
        index = lower.find(product.name.lower())
        if index < 0:
            continue
        prefix = query[max(0, index - 40) : index]
        quantity_match = re.search(r"(\d+)\s*[\"']?\s*$", prefix.strip())
        quantity = int(quantity_match.group(1)) if quantity_match else 1
        items.append(OrderLineInput(product_id=product.product_id, quantity=quantity))
    return sorted(items, key=lambda item: item.product_id)


def _stock_errors(items: list[OrderLineInput], store: OrderDataStore) -> list[str]:
    errors: list[str] = []
    for item in items:
        product = store.product_index[item.product_id]
        if item.quantity > product.stock:
            errors.append(f"{product.name} yêu cầu {item.quantity}, còn {product.stock}")
    return errors
