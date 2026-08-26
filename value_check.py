# 完整的参数验证
class ParameterValidoator:
    """参数验证器"""

    def __init__(self, tool_def: dict):
        self.tool_def = tool_def

    def validate(self, params: dict):
        all_errors = []

        #检查必填参数
        required_errors = self.validate_required(params)
        all_errors.extend(required_errors)

        #检查参数类型
        type_errors = self.validate_type(params)
        all_errors.extend(type_errors)

        #检查参数范围
        range_errors = self.validate_range(params)
        all_errors.extend(range_errors)

        #检查额外参数
        extra_errors = self.validate_extra(params)
        all_errors.extend(extra_errors)

        return len(all_errors) == 0, all_errors
    
    def validate_required(self, params: dict):
        """检查必填参数"""
        errors = []
        required_params = self.tool_def["parameters"].get("required", [])

        for param_name in required_params:
            if param_name not in params or params[param_name] is None:
                errors.append(f"必填参数 {param_name} 缺失")
        
        return errors

    def validate_type(self, params: dict):
        """验证参数类型"""
        errors = []

        for param_name, param_value in params.items():
            if param_name in self.tool_def["parameters"]["properties"]:
                param_def = self.tool_def["parameters"]["properties"][param_name]
                expected_type = param_def.get("type")

                if expected_type == "string" and not isinstance(param_value, str):
                    errors.append(f"参数 {param_name} 应该是字符串类型,实际为 {type(param_value).__name__}")
                elif expected_type == "integer" and not isinstance(param_value, int):
                    errors.append(f"参数 {param_name} 应该是整数类型,实际为 {type(param_value).__name__}")
                elif expected_type == "number" and not isinstance(param_value, (int, float)):
                    errors.append(f"参数 {param_name} 应该是数字类型,实际为 {type(param_value).__name__}")
                elif expected_type == "boolean" and not isinstance(param_value, bool):
                    errors.append(f"参数 {param_name} 应该是布尔类型,实际为 {type(param_value).__name__}")
        return errors

    def validate_range(self, params: dict):
        """验证参数范围"""
        errors = []

        for param_name, param_value in params.items():
            if param_name in self.tool_def["parameters"]["properties"]:
                param_def = self.tool_def["parameters"]["properties"][param_name]

                #检查最小值
                if "minimum" in param_def and  param_value < param_def["minimum"]:
                    errors.append(f"参数 {param_name} 不能小于 {param_def['minimum']}")

                #检查最大值
                if "maximum" in param_def and  param_value > param_def["maximum"]:
                    errors.append(f"参数 {param_name} 不能大于 {param_def['maximum']}")

                #检查枚举值
                if "enum" in param_def and param_value not in param_def["enum"]:
                    errors.append(f"参数 {param_name} 仅允许取值 {param_def['enum']}")
        return errors
    def validate_extra(self, params: dict):
        """检查额外参数"""
        errors = []
        defind_params = set(self.tool_def["parameters"]["properties"].keys())
        provided_params = set(params.keys())

        extra_params = provided_params - defind_params
        if extra_params:
            errors.append(f"额外参数 {extra_params}")
        return errors


weather_tool = {
    "parameters": {
        "required": ["city", "date"],
        "properties": {
            "city": {"type": "string"},
            "date": {"type": "string", "enum": ["今天", "明天", "后天"]},
        },
    }
}

validator = ParameterValidoator(weather_tool)
params = {"city": "北京", "date": "明天", "extra": "不应该有的参数"}
is_valid, errors = validator.validate(params)

if is_valid:
    print("参数验证通过")
else:
    print("参数验证失败:")
    for error in errors:
        print(f"  - {error}")