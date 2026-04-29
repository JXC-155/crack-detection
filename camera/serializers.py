from rest_framework import serializers
from .models import InspectionRecord
from django.core.files.images import get_image_dimensions

class InspectionRecordSerializer(serializers.ModelSerializer):
    # class Meta:
    #     model = InspectionRecord
    #     fields = "__all__"
    #     extra_kwargs = {
    #         "image": {"required": True},
    #         "location_code": {"required": True}
    #     }
    class Meta:
        model = InspectionRecord
        fields = "__all__"
        extra_kwargs = {
            # "image": {
            #     "required": True,
            #     "write_only": True,  # 图片不直接返回URL，通过自定义字段返回
            # },
            "location_code": {"required": True},
            'id': {'read_only': True}
        }

    # 自定义图片URL字段（只读）
    # def get_image_url(self, obj):
    #     if obj.image:
    #         return obj.image.url
    #     return None
    #
    # # 图片安全校验
    # def validate_image(self, value):
    #     # 1. 检查文件类型
    #     if not value.content_type in ["image/jpeg", "image/png","image/jpg"]:
    #         raise serializers.ValidationError("仅支持JPEG/PNG/jpg格式")
    #
    #     # 2. 检查文件大小（限制为5MB以内）
    #     max_size = 5 * 1024 * 1024
    #     if value.size > max_size:
    #         raise serializers.ValidationError(f"图片大小不能超过{max_size//1024//1024}MB")
    #
    #     # 3. 检查图片尺寸（可选）
    #     width, height = get_image_dimensions(value)
    #     if width < 100 or height < 100:
    #         raise serializers.ValidationError("图片分辨率过低（最小100x100像素）")
    #
    #     return value

    # def validate_location_code(self, value):
        """校验位置编码是否已存在（创建时）"""
        # if self.instance is None and InspectionRecord.objects.filter(location_code=value).exists():
        #     raise serializers.ValidationError("位置编码已存在")
        # return value










