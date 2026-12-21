"""Nome de estratégia dos cavalos: o mesmo formato dos galgos, só com ASCII (" * " e "-")."""
from functools import partial

from src.core.strategy_name import format_strategy_name as _format_strategy_name

format_strategy_name = partial(_format_strategy_name, sep=" * ", dash="-")
