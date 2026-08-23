with Ada.Finalization;
with Interfaces.C;         use Interfaces.C;
with Interfaces.C.Strings; use Interfaces.C.Strings;

with Ada_C_Error_Codes; use Ada_C_Error_Codes;

package body Torch.Images is

   function New_MNIST_Tensor_From_Image
     (File_Name   : Chars_Ptr;
      Auto_Invert : UInt8_T;
      Mean        : C_Double;
      Deviation   : C_Double;
      Err         : Ada_C_Error_Access) return Shadow_Tensor_Access
   with
     Import => True,
     Convention => CPP,
     External_Name => "new_mnist_tensor_from_image";

   function New_Grayscale_28x28_Tensor_From_Image
     (File_Name   : Chars_Ptr;
      Auto_Invert : UInt8_T;
      Mean        : C_Double;
      Deviation   : C_Double;
      Err         : Ada_C_Error_Access) return Shadow_Tensor_Access
   with
     Import => True,
     Convention => CPP,
     External_Name => "new_grayscale_28x28_tensor_from_image";

   procedure Tensor_Save_Grayscale_Grid
     (Images    : Shadow_Tensor_Access;
      File_Name : Chars_Ptr;
      Columns   : Int64_T;
      Padding   : Int64_T;
      Err       : Ada_C_Error_Access)
   with
     Import => True,
     Convention => CPP,
     External_Name => "tensor_save_grayscale_grid";

   function Load_MNIST_Image
     (File_Name   : String;
      Auto_Invert : Boolean := True;
      Mean        : Long_Float := 0.1307;
      Deviation   : Long_Float := 0.3081) return Tensor
   is
      C_File_Name : aliased Char_Array := To_C (File_Name);
      Err         : aliased Ada_C_Error_Type;
   begin
      return Result : Tensor :=
        (Ada.Finalization.Controlled with
         Shadow_Tensor => New_MNIST_Tensor_From_Image
           (To_Chars_Ptr (C_File_Name'Unchecked_Access),
            (if Auto_Invert then 1 else 0),
            C_Double (Mean),
            C_Double (Deviation),
            Err'Unchecked_Access))
      do
         Check_Error (Err);
         if Result.Shadow_Tensor = null then
            raise Storage_Error with "could not allocate image tensor";
         end if;
      end return;
   end Load_MNIST_Image;

   function Load_Grayscale_28x28_Image
     (File_Name   : String;
      Auto_Invert : Boolean := True;
      Mean        : Long_Float := 0.0;
      Deviation   : Long_Float := 1.0) return Tensor
   is
      C_File_Name : aliased Char_Array := To_C (File_Name);
      Err         : aliased Ada_C_Error_Type;
   begin
      return Result : Tensor :=
        (Ada.Finalization.Controlled with
         Shadow_Tensor => New_Grayscale_28x28_Tensor_From_Image
           (To_Chars_Ptr (C_File_Name'Unchecked_Access),
            (if Auto_Invert then 1 else 0),
            C_Double (Mean),
            C_Double (Deviation),
            Err'Unchecked_Access))
      do
         Check_Error (Err);
         if Result.Shadow_Tensor = null then
            raise Storage_Error with "could not allocate image tensor";
         end if;
      end return;
   end Load_Grayscale_28x28_Image;

   procedure Save_Grayscale_Grid
     (Images    : Tensor;
      File_Name : String;
      Columns   : Positive := 4;
      Padding   : Natural := 2)
   is
      C_File_Name : aliased Char_Array := To_C (File_Name);
      Err         : aliased Ada_C_Error_Type;
   begin
      Tensor_Save_Grayscale_Grid
        (Images.Shadow_Tensor,
         To_Chars_Ptr (C_File_Name'Unchecked_Access),
         Int64_T (Columns),
         Int64_T (Padding),
         Err'Unchecked_Access);
      Check_Error (Err);
   end Save_Grayscale_Grid;

end Torch.Images;
