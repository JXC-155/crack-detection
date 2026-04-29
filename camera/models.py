from django.db import models

# Create your models here.


# Create your models here.
from django.db import models
from django.core.validators import FileExtensionValidator


#  单表操作
class InspectionRecord(models.Model):
    # 巡检记录字段
    location_code = models.CharField(max_length=50, unique=True, verbose_name="位置编码")
    image = models.CharField(max_length=255, blank=True, verbose_name="巡检图片路径")
    image_backbone = models.CharField(max_length=255, blank=True, verbose_name="裂纹图片路径")
    image_depth = models.CharField(max_length=255, blank=True, verbose_name="深度图片路径")
    crack_status = models.BooleanField(default=False,  verbose_name="是否有裂缝",help_text="是否有裂纹")
    crack_length = models.FloatField(null=True, blank=True, verbose_name="裂纹长度",help_text="请输入裂纹的长度（单位：mm）")
    detection_result = models.CharField(max_length=50, blank=True, verbose_name="识别结果")
    disposal_type = models.CharField(max_length=50, blank=True, verbose_name="处置类型")
    created_at = models.DateTimeField(auto_now_add=True, verbose_name="创建时间")
    updated_at = models.DateTimeField(auto_now=True, verbose_name="更新时间")
    class Meta:
        db_table = "camera_db"
        verbose_name = "巡检记录"
        verbose_name_plural = verbose_name
        ordering = ["-created_at"]


    def __str__(self):
        return f"{self.location_code}"


